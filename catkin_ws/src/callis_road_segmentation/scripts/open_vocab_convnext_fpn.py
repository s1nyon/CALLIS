"""Open-vocabulary aerial segmentation with a frozen OpenCLIP ConvNeXt backbone.

The module deliberately keeps all CLIP parameters frozen and trains only a small
FPN decoder.  Dense CLIP features from the native stride-32 projection are used
both as a residual anchor and as a preservation target during training.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F


TRAINABLE_IDS = (1, 2, 3, 5, 6, 7, 8)

AERIAL_PROMPT_TEMPLATES = (
    "an aerial top-down view of {}",
    "a nadir drone photograph of {}",
    "a satellite image of {}",
    "overhead view of {}",
)

DEFAULT_CALLIS_OPEN_PROMPTS: Dict[int, Tuple[str, List[str]]] = {
    1: (
        "Road",
        [
            "asphalt road",
            "paved street",
            "dark grey road surface",
            "highway intersection",
        ],
    ),
    2: (
        "Building",
        [
            "building roof",
            "house rooftop",
            "commercial building",
            "gas station canopy",
            "warehouse roof",
        ],
    ),
    3: (
        "Vegetation",
        [
            "green trees",
            "tree canopy",
            "dense bushes and foliage",
            "forest trees",
        ],
    ),
    5: (
        "Sidewalk",
        [
            "concrete sidewalk",
            "pedestrian pavement",
            "roadside curb and walkway",
            "grey concrete plaza",
        ],
    ),
    6: (
        "Terrain",
        [
            "bare soil",
            "sandy ground",
            "dry grass terrain",
            "dirt field",
            "sand and earth",
        ],
    ),
    7: (
        "Vehicle",
        [
            "parked car",
            "automobile on road",
            "truck or van",
            "vehicle from above",
        ],
    ),
    8: (
        "Other",
        [
            "ocean water",
            "blue sea coastline",
            "radio tower",
            "metal structure",
            "street light pole",
        ],
    ),
}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

_STAGE_CHANNELS = (128, 256, 512, 1024)
_FPN_NORM_GROUPS = 16
_NORMALIZE_EPS = 1e-6


def _resolve_device(device: Union[str, torch.device]) -> torch.device:
    """Resolve ``"auto"`` to CUDA, Apple MPS, or CPU."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _alpha_to_logit(alpha: float) -> float:
    alpha = min(max(float(alpha), 1e-4), 1.0 - 1e-4)
    return math.log(alpha / (1.0 - alpha))


class OpenVocabFPNDecoder(nn.Module):
    """Lightweight FPN that preserves the native CLIP embedding manifold."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int, int] = (128, 256, 512, 1024),
        fpn_dim: int = 256,
        embed_dim: int = 640,
        dropout: float = 0.1,
        init_residual_alpha: float = 0.35,
    ) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("in_channels must contain four backbone widths")
        if fpn_dim % _FPN_NORM_GROUPS != 0:
            raise ValueError(
                f"fpn_dim ({fpn_dim}) must be divisible by "
                f"{_FPN_NORM_GROUPS} for GroupNorm"
            )

        self.in_channels = tuple(int(c) for c in in_channels)
        self.fpn_dim = int(fpn_dim)
        self.embed_dim = int(embed_dim)

        self.lateral = nn.ModuleList(
            nn.Conv2d(channels, fpn_dim, kernel_size=1)
            for channels in self.in_channels
        )
        self.refine = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    fpn_dim,
                    fpn_dim,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(_FPN_NORM_GROUPS, fpn_dim),
                nn.GELU(),
            )
            for _ in range(4)
        )

        # Fuse the four stride-4 maps, then produce the final embedding.
        self.concat_fuse = nn.Conv2d(
            fpn_dim * 4, fpn_dim, kernel_size=1, bias=False
        )
        self.fuse_norm = nn.GroupNorm(_FPN_NORM_GROUPS, fpn_dim)
        self.fuse_act = nn.GELU()
        self.post = nn.Sequential(
            nn.Conv2d(
                fpn_dim,
                fpn_dim,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(_FPN_NORM_GROUPS, fpn_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(fpn_dim, embed_dim, kernel_size=1),
        )

        self.residual_alpha_logit = nn.Parameter(
            torch.tensor(_alpha_to_logit(init_residual_alpha))
        )
        self.log_logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    @property
    def logit_scale(self) -> torch.Tensor:
        """Temperature used for dense text-image logits."""
        return self.log_logit_scale.clamp(
            min=math.log(5.0), max=math.log(50.0)
        ).exp()

    def forward(
        self,
        feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        f_clip_native: torch.Tensor,
    ) -> torch.Tensor:
        if len(feats) != 4:
            raise ValueError("feats must contain four multi-scale maps")

        # 1x1 lateral projections followed by top-down additive fusion.
        pyramid = [
            lateral(feat) for lateral, feat in zip(self.lateral, feats)
        ]
        for level in (2, 1, 0):
            pyramid[level] = pyramid[level] + F.interpolate(
                pyramid[level + 1],
                size=pyramid[level].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # Refine every level, then bring all levels to the stride-4 grid.
        target_hw = pyramid[0].shape[-2:]
        fused_levels = []
        for level, block in enumerate(self.refine):
            current = block(pyramid[level])
            if current.shape[-2:] != target_hw:
                current = F.interpolate(
                    current,
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )
            fused_levels.append(current)

        decoded = self.concat_fuse(torch.cat(fused_levels, dim=1))
        decoded = self.fuse_act(self.fuse_norm(decoded))
        decoded = self.post(decoded)

        # Preserve the native CLIP direction while allowing the decoder to add
        # task-specific local detail.  Normalization is done in fp32 for
        # numerical stability under autocast.
        decoded = F.normalize(decoded.float(), dim=1, eps=_NORMALIZE_EPS)
        anchor = F.normalize(
            f_clip_native.float(), dim=1, eps=_NORMALIZE_EPS
        )
        if anchor.shape[-2:] != decoded.shape[-2:]:
            anchor = F.interpolate(
                anchor,
                size=decoded.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            anchor = F.normalize(anchor, dim=1, eps=_NORMALIZE_EPS)

        alpha = torch.sigmoid(self.residual_alpha_logit).to(decoded.dtype)
        fused = alpha * anchor + (1.0 - alpha) * decoded
        return F.normalize(fused, dim=1, eps=_NORMALIZE_EPS)


class OpenVocabAerialSegmenter(nn.Module):
    """Frozen OpenCLIP ConvNeXt + trainable FPN for aerial open-vocabulary masks."""

    def __init__(
        self,
        model_name: str = "convnext_base_w",
        pretrained: str = "laion2b_s13b_b82k_augreg",
        fpn_dim: int = 256,
        device: Union[str, torch.device] = "auto",
        input_size: int = 512,
    ) -> None:
        super().__init__()
        self.model_name = str(model_name)
        self.pretrained = str(pretrained)
        self.fpn_dim = int(fpn_dim)
        self.input_size = int(input_size)
        self.device = _resolve_device(device)

        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name=self.model_name,
            pretrained=self.pretrained,
        )
        self.clip_model = clip_model
        self.embed_dim = int(self.clip_model.visual.head.proj.out_features)

        for parameter in self.clip_model.parameters():
            parameter.requires_grad = False
        self.clip_model.to(self.device)
        self.clip_model.eval()

        self.decoder = OpenVocabFPNDecoder(
            in_channels=_STAGE_CHANNELS,
            fpn_dim=self.fpn_dim,
            embed_dim=self.embed_dim,
        ).to(self.device)

        self._tokenizer = open_clip.get_tokenizer(self.model_name)

    def train(self, mode: bool = True) -> "OpenVocabAerialSegmenter":
        """Train the decoder while keeping all frozen CLIP statistics in eval."""
        super().train(mode)
        self.clip_model.eval()
        return self

    @torch.no_grad()
    def encode_text_queries(
        self,
        queries: Sequence[str],
        use_aerial_templates: bool = True,
    ) -> torch.Tensor:
        """Encode queries into L2-normalized float32 prototypes ``[K, D]``."""
        queries = list(queries)
        if not queries:
            return torch.empty(
                (0, self.embed_dim),
                device=self.device,
                dtype=torch.float32,
            )

        if use_aerial_templates:
            prompts = [
                template.format(query)
                for query in queries
                for template in AERIAL_PROMPT_TEMPLATES
            ]
            prompts_per_query = len(AERIAL_PROMPT_TEMPLATES)
        else:
            prompts = queries
            prompts_per_query = 1

        tokens = self._tokenizer(prompts).to(self.device)
        text_features = self.clip_model.encode_text(tokens).float()
        text_features = F.normalize(
            text_features, dim=-1, eps=_NORMALIZE_EPS
        )

        if prompts_per_query > 1:
            text_features = text_features.reshape(
                len(queries), prompts_per_query, -1
            ).mean(dim=1)

        return F.normalize(text_features, dim=-1, eps=_NORMALIZE_EPS)

    @torch.no_grad()
    def encode_prompt_bank(
        self,
        prompt_bank: Dict[int, Tuple[str, List[str]]] = DEFAULT_CALLIS_OPEN_PROMPTS,
    ) -> Tuple[np.ndarray, List[str], torch.Tensor]:
        """Build one prototype per class from a class id -> (name, prompts) bank."""
        class_ids: List[int] = []
        class_names: List[str] = []
        prototypes: List[torch.Tensor] = []

        for class_id, (class_name, prompts) in prompt_bank.items():
            if not prompts:
                raise ValueError(
                    f"Prompt bank entry {class_id} ({class_name}) has no prompts"
                )
            prompt_features = self.encode_text_queries(
                prompts, use_aerial_templates=True
            )
            prototype = F.normalize(
                prompt_features.mean(dim=0), dim=0, eps=_NORMALIZE_EPS
            )
            class_ids.append(int(class_id))
            class_names.append(str(class_name))
            prototypes.append(prototype)

        if not prototypes:
            return (
                np.empty((0,), dtype=np.int64),
                [],
                torch.empty(
                    (0, self.embed_dim),
                    device=self.device,
                    dtype=torch.float32,
                ),
            )

        return (
            np.asarray(class_ids, dtype=np.int64),
            class_names,
            torch.stack(prototypes, dim=0).to(self.device),
        )

    @torch.no_grad()
    def extract_backbone_features(
        self, x_norm: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """Run the frozen trunk and return stride-4..32 maps plus native CLIP."""
        trunk = self.clip_model.visual.trunk
        x = trunk.stem(x_norm)
        c0 = trunk.stages[0](x)
        c1 = trunk.stages[1](c0)
        c2 = trunk.stages[2](c1)
        c3 = trunk.stages[3](c2)

        f_norm = trunk.head.norm(c3)
        f_clip = self.clip_model.visual.head.proj(
            f_norm.permute(0, 2, 3, 1).contiguous()
        )
        f_clip_native = f_clip.permute(0, 3, 1, 2).contiguous().float()
        f_clip_native = F.normalize(
            f_clip_native, dim=1, eps=_NORMALIZE_EPS
        )
        return (c0, c1, c2, c3), f_clip_native

    def forward_dense_features(
        self, x_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return stride-4 open-vocabulary features and stride-32 CLIP anchor."""
        feats, f_clip_native = self.extract_backbone_features(x_norm)
        f_dense = self.decoder(feats, f_clip_native)
        return f_dense, f_clip_native

    def forward_logits(
        self,
        x_norm: torch.Tensor,
        text_protos: torch.Tensor,
        out_hw: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute dense class logits in a single decoder forward pass."""
        f_dense, f_clip_native = self.forward_dense_features(x_norm)
        text_protos = text_protos.to(
            device=f_dense.device, dtype=f_dense.dtype
        )
        logits = self.decoder.logit_scale.to(f_dense.dtype) * torch.einsum(
            "bdhw,kd->bkhw", f_dense, text_protos
        )
        if out_hw is not None:
            logits = F.interpolate(
                logits,
                size=tuple(int(v) for v in out_hw),
                mode="bilinear",
                align_corners=False,
            )
        return logits, f_dense, f_clip_native

    @torch.no_grad()
    def predict_rgb(
        self,
        rgb_u8: np.ndarray,
        text_protos: torch.Tensor,
        class_ids: np.ndarray,
        out_hw: Optional[Tuple[int, int]] = None,
        feat_grid_hw: Tuple[int, int] = (32, 32),
    ) -> Dict[str, np.ndarray]:
        """Segment one RGB uint8 image and return NumPy outputs for mapping."""
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3:
            raise ValueError("rgb_u8 must have shape (H, W, >=3)")
        if len(feat_grid_hw) != 2:
            raise ValueError("feat_grid_hw must be a (height, width) pair")

        original_hw = (int(rgb_u8.shape[0]), int(rgb_u8.shape[1]))
        target_hw = (
            (int(out_hw[0]), int(out_hw[1])) if out_hw is not None else original_hw
        )

        rgb = torch.from_numpy(
            np.ascontiguousarray(rgb_u8[:, :, :3])
        ).to(self.device)
        image = rgb.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        image = F.interpolate(
            image,
            size=(self.input_size, self.input_size),
            mode="bilinear",
            align_corners=False,
        )
        mean = torch.tensor(
            CLIP_MEAN, device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            CLIP_STD, device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        x_norm = (image - mean) / std
        text_protos = text_protos.detach().to(
            device=self.device, dtype=torch.float32
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.device.type == "cuda",
        ):
            logits, f_dense, _ = self.forward_logits(
                x_norm, text_protos, out_hw=target_hw
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        infer_ms = float((time.perf_counter() - start) * 1000.0)

        probs = torch.softmax(logits.float(), dim=1)
        confidence, class_index = probs.max(dim=1)

        class_ids_np = np.asarray(class_ids)
        if class_ids_np.ndim != 1 or class_ids_np.shape[0] != probs.shape[1]:
            raise ValueError(
                "class_ids must be a 1-D array aligned with text_protos"
            )
        class_map = class_ids_np[class_index[0].cpu().numpy()].astype(
            np.uint8, copy=False
        )
        confidence_np = (
            confidence[0].cpu().numpy().astype(np.float32, copy=False)
        )
        probs_np = probs[0].cpu().numpy().astype(np.float32, copy=False)

        pooled = F.adaptive_avg_pool2d(
            f_dense.float(), tuple(int(v) for v in feat_grid_hw)
        )
        pooled = F.normalize(pooled, dim=1, eps=_NORMALIZE_EPS)
        dense_feat = (
            pooled[0].half().cpu().numpy().astype(np.float16, copy=False)
        )

        return {
            "class_id": class_map,
            "confidence": confidence_np,
            "probs": probs_np,
            "dense_feat": dense_feat,
            "infer_ms": infer_ms,
        }

    def save_decoder_checkpoint(
        self,
        path: Union[str, Path],
        metadata: Optional[dict] = None,
    ) -> None:
        """Save only the lightweight decoder weights and reconstruction metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "decoder": self.decoder.state_dict(),
                "model_name": self.model_name,
                "pretrained": self.pretrained,
                "fpn_dim": self.fpn_dim,
                "input_size": self.input_size,
                "metadata": metadata if metadata is not None else {},
            },
            path,
        )

    def load_decoder_checkpoint(self, path: Union[str, Path]) -> dict:
        """Load decoder weights and return the checkpoint metadata."""
        checkpoint = torch.load(
            Path(path), map_location=self.device, weights_only=False
        )
        if not isinstance(checkpoint, dict) or "decoder" not in checkpoint:
            raise ValueError("Checkpoint does not contain decoder weights")

        self.decoder.load_state_dict(checkpoint["decoder"])
        self.decoder.to(self.device)
        return checkpoint.get("metadata", {})


def compute_open_vocab_loss(
    logits: torch.Tensor,
    target_ch: torch.Tensor,
    f_dense: torch.Tensor,
    f_clip_native: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    ignore_index: int = -1,
    dice_weight: float = 0.5,
    distill_weight: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """Cross-entropy, valid-pixel soft Dice, and CLIP-preservation loss."""
    if logits.ndim != 4:
        raise ValueError("logits must have shape (B, K, H, W)")
    num_classes = int(logits.shape[1])
    target = target_ch.to(device=logits.device, dtype=torch.long)

    valid = (
        (target != int(ignore_index))
        & (target >= 0)
        & (target < num_classes)
    )
    safe_target = target.masked_fill(~valid, int(ignore_index))

    if bool(valid.any()):
        if class_weights is not None:
            class_weights = class_weights.to(
                device=logits.device, dtype=logits.dtype
            )
        ce = F.cross_entropy(
            logits,
            safe_target,
            weight=class_weights,
            ignore_index=int(ignore_index),
        )
    else:
        ce = logits.sum() * 0.0

    # Soft Dice, restricted to valid pixels and classes present in the batch.
    probs = torch.softmax(logits, dim=1)
    valid_mask = valid.unsqueeze(1)
    probs = probs * valid_mask.to(probs.dtype)
    one_hot_target = F.one_hot(
        safe_target.clamp(min=0, max=max(num_classes - 1, 0)),
        num_classes=num_classes,
    )
    one_hot_target = one_hot_target.permute(0, 3, 1, 2).to(probs.dtype)
    one_hot_target = one_hot_target * valid_mask.to(one_hot_target.dtype)

    reduce_dims = (0, 2, 3)
    intersection = (probs * one_hot_target).sum(dim=reduce_dims)
    denominator = probs.sum(dim=reduce_dims) + one_hot_target.sum(
        dim=reduce_dims
    )
    dice_per_class = (2.0 * intersection + _NORMALIZE_EPS) / (
        denominator + _NORMALIZE_EPS
    )
    present = torch.bincount(
        safe_target[valid], minlength=num_classes
    ) > 0
    if bool(present.any()):
        dice = 1.0 - dice_per_class[present].mean()
    else:
        dice = logits.sum() * 0.0

    pooled = F.adaptive_avg_pool2d(
        f_dense.float(), f_clip_native.shape[-2:]
    )
    pooled = F.normalize(pooled, dim=1, eps=_NORMALIZE_EPS)
    anchor = F.normalize(
        f_clip_native.float(), dim=1, eps=_NORMALIZE_EPS
    )
    distill = (1.0 - (pooled * anchor).sum(dim=1)).mean()

    total = ce + float(dice_weight) * dice + float(distill_weight) * distill
    return {
        "loss": total,
        "ce": ce,
        "dice": dice,
        "distill": distill,
    }