"""Dense Open-Vocabulary 2D Visual-Language Encoder (ClearCLIP / SCLIP on OpenCLIP ViT).

Extracts spatially-aligned dense 512-D CLIP feature maps from high-altitude nadir
aerial RGB images in a single forward pass per tile (zero training required):
  - Dynamically interpolates ViT-B/16 2D positional embeddings to arbitrary tile sizes (e.g. 448x448).
  - Applies ClearCLIP/SCLIP self-self attention (q-q + k-k) on the final transformer block
    without residual/FFN distortion, preserving crisp spatial locality in CLIP text-image space.
  - Supports arbitrary open-vocabulary text prompt encoding with aerial/nadir prompt ensembling.
  - Applies fast edge-aware joint bilateral upsampling so 1024x1024 semantic maps have
    crisp roof/road/tree/vehicle boundaries.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import open_clip
import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

AERIAL_PROMPT_TEMPLATES = (
    "an aerial top-down view of {}",
    "a nadir drone photograph of {}",
    "a satellite image of {}",
    "overhead view of {}",
)

# Default Callis v1-aligned open-vocabulary prompt bank (can be hot-swapped or extended anytime!)
DEFAULT_CALLIS_OPEN_PROMPTS: Dict[int, Tuple[str, List[str]]] = {
    1: ("Road", ["asphalt road", "paved street", "dark grey road surface", "highway intersection"]),
    2: ("Building", ["building roof", "house rooftop", "commercial building", "gas station canopy", "warehouse roof"]),
    3: ("Vegetation", ["green trees", "tree canopy", "dense bushes and foliage", "forest trees"]),
    5: ("Sidewalk", ["concrete sidewalk", "pedestrian pavement", "roadside curb and walkway", "grey concrete plaza"]),
    6: ("Terrain", ["bare soil", "sandy ground", "dry grass terrain", "dirt field", "sand and earth"]),
    7: ("Vehicle", ["parked car", "automobile on road", "truck or van", "vehicle from above"]),
    8: ("Other", ["ocean water", "blue sea coastline", "radio tower", "metal structure", "street light pole"]),
}


def _interpolate_pos_embed(pos_embed: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Bicubic-interpolate ViT [1 + N, D] positional embeddings to (1 + H*W, D)."""
    cls_pos = pos_embed[:1]  # (1, D)
    patch_pos = pos_embed[1:]  # (N, D)
    n_orig = patch_pos.shape[0]
    gs_orig = int(round(math.sqrt(n_orig)))
    if (gs_orig, gs_orig) == target_hw:
        return pos_embed
    D = patch_pos.shape[1]
    grid = patch_pos.reshape(1, gs_orig, gs_orig, D).permute(0, 3, 1, 2)  # (1, D, gs, gs)
    grid_up = F.interpolate(grid, size=target_hw, mode="bicubic", align_corners=False)
    patch_up = grid_up.permute(0, 2, 3, 1).reshape(-1, D)
    return torch.cat([cls_pos, patch_up], dim=0)


class ClearClipDenseEncoder:
    """Zero-shot dense open-vocabulary feature extractor using ClearCLIP on ViT-B-16."""

    def __init__(
        self,
        model_name: str = "ViT-B-16",
        pretrained: str = "openai",
        device: str = "auto",
        tile_size: int = 448,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.tile_size = int(tile_size)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.visual = self.model.visual
        self.patch_size = int(self.visual.patch_size[0] if isinstance(self.visual.patch_size, tuple) else self.visual.patch_size)
        self.mean = torch.tensor(CLIP_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_text_queries(
        self,
        queries: Sequence[str],
        use_aerial_templates: bool = True,
    ) -> torch.Tensor:
        """Encode a list of arbitrary text queries into L2-normalized [K, D] tensor on device."""
        embs = []
        for q in queries:
            prompts = [tpl.format(q) for tpl in AERIAL_PROMPT_TEMPLATES] if use_aerial_templates else [q]
            tokens = self.tokenizer(prompts).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                feat = self.model.encode_text(tokens).float()
            feat = F.normalize(feat, dim=-1).mean(dim=0)
            feat = F.normalize(feat, dim=-1)
            embs.append(feat)
        return torch.stack(embs, dim=0)  # (K, D)

    @torch.no_grad()
    def encode_prompt_bank(
        self,
        prompt_bank: Dict[int, Tuple[str, List[str]]] = DEFAULT_CALLIS_OPEN_PROMPTS,
    ) -> Tuple[np.ndarray, List[str], torch.Tensor]:
        """Encode grouped prompt bank -> (class_ids [K], names [K], prototypes [K, D])."""
        cids = sorted(prompt_bank.keys())
        names = []
        protos = []
        for cid in cids:
            name, phrases = prompt_bank[cid]
            names.append(name)
            sub_embs = self.encode_text_queries(phrases, use_aerial_templates=True)
            proto = F.normalize(sub_embs.mean(dim=0), dim=-1)
            protos.append(proto)
        return np.array(cids, dtype=np.uint8), names, torch.stack(protos, dim=0)

    @torch.no_grad()
    def _forward_clearclip_batch(self, x: torch.Tensor) -> torch.Tensor:
        """Run ClearCLIP/SCLIP dense patch extraction on batch x [B, 3, H, W] -> [B, D, gh, gw]."""
        v = self.visual
        B, _, H, W = x.shape
        gh, gw = H // self.patch_size, W // self.patch_size

        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            x = v.conv1(x)  # (B, width, gh, gw)
            x = x.reshape(B, x.shape[1], -1).permute(0, 2, 1)  # (B, N, width)
            cls_tok = v.class_embedding.to(x.dtype).view(1, 1, -1).expand(B, -1, -1)
            x = torch.cat([cls_tok, x], dim=1)  # (B, 1+N, width)

            pos = _interpolate_pos_embed(v.positional_embedding, (gh, gw)).to(x.dtype)
            x = x + pos.unsqueeze(0)
            x = v.ln_pre(x)

            # Transformer blocks 0 .. L-2 (open_clip >= 2.24 / 4.x uses batch_first (B, L, D))
            blocks = v.transformer.resblocks
            is_batch_first = bool(getattr(v.transformer, "batch_first", True))
            if not is_batch_first:
                x = x.permute(1, 0, 2)  # (L_seq, B, width)

            for blk in blocks[:-1]:
                x = blk(x)

            # Final block: ClearCLIP / SCLIP patch-only self-self attention (EXCLUDE CLS token 0!)
            last_blk = blocks[-1]
            y = last_blk.ln_1(x)
            if not is_batch_first:
                y = y.permute(1, 0, 2)  # (B, 1+N, width)
            y_patches = y[:, 1:, :]  # (B, N, width) — exclude CLS attention sink!

            attn = last_blk.attn
            num_heads = attn.num_heads
            head_dim = y_patches.shape[-1] // num_heads
            if hasattr(attn, "in_proj_weight") and attn.in_proj_weight is not None:
                qkv = F.linear(y_patches, attn.in_proj_weight, attn.in_proj_bias)
            else:
                qkv = attn.qkv(y_patches)
            q, k, val = qkv.chunk(3, dim=-1)

            q = q.reshape(B, -1, num_heads, head_dim).permute(0, 2, 1, 3)  # (B, H, N, d)
            k = k.reshape(B, -1, num_heads, head_dim).permute(0, 2, 1, 3)
            val = val.reshape(B, -1, num_heads, head_dim).permute(0, 2, 1, 3)

            scale = head_dim ** -0.5
            attn_logits = (torch.matmul(q, q.transpose(-2, -1)) + torch.matmul(k, k.transpose(-2, -1))) * (0.5 * scale)
            attn_probs = torch.softmax(attn_logits, dim=-1)
            out = torch.matmul(attn_probs, val)  # (B, H, N, d)
            out = out.permute(0, 2, 1, 3).reshape(B, -1, num_heads * head_dim)
            if hasattr(attn, "out_proj"):
                out = F.linear(out, attn.out_proj.weight, attn.out_proj.bias)
            else:
                out = attn.proj(out)

            # Apply ln_post and CLIP text-image projection directly to patch tokens
            patch_feats = v.ln_post(out)
            if v.proj is not None:
                patch_feats = patch_feats @ v.proj

        patch_feats = F.normalize(patch_feats.float(), dim=-1)  # (B, gh*gw, D)
        return patch_feats.reshape(B, gh, gw, -1).permute(0, 3, 1, 2)  # (B, D, gh, gw)

    @torch.no_grad()
    def encode_image_dense(
        self,
        rgb_u8: np.ndarray,
        tile_grid: int = 2,
        out_grid_hw: Tuple[int, int] = (48, 48),
    ) -> torch.Tensor:
        """Extract dense L2-normalized [D, out_h, out_w] open-vocab feature map from RGB image."""
        H, W = rgb_u8.shape[:2]
        crops = []
        # Global context tile + overlapping local tiles for multi-scale open-vocab accuracy
        crops.append((0, 0, H, W, 0.35))
        if tile_grid > 1:
            step_h = int(round(H / tile_grid))
            step_w = int(round(W / tile_grid))
            pad_h = int(round(step_h * 0.20))
            pad_w = int(round(step_w * 0.20))
            for r in range(tile_grid):
                for c in range(tile_grid):
                    y0 = max(0, r * step_h - pad_h)
                    x0 = max(0, c * step_w - pad_w)
                    y1 = min(H, (r + 1) * step_h + pad_h)
                    x1 = min(W, (c + 1) * step_w + pad_w)
                    crops.append((y0, x0, y1, x1, 0.65))

        tensors = []
        for y0, x0, y1, x1, _ in crops:
            crop = cv2.resize(rgb_u8[y0:y1, x0:x1], (self.tile_size, self.tile_size), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(crop).to(self.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
            tensors.append(t)

        batch = (torch.stack(tensors, dim=0) - self.mean) / self.std
        feats_batch = self._forward_clearclip_batch(batch)  # (N_crops, D, gh, gw)

        D = feats_batch.shape[1]
        oh, ow = out_grid_hw
        acc = torch.zeros((D, oh, ow), device=self.device, dtype=torch.float32)
        w_acc = torch.zeros((1, oh, ow), device=self.device, dtype=torch.float32)

        for idx, (y0, x0, y1, x1, weight) in enumerate(crops):
            oy0 = int(round(y0 * oh / H))
            ox0 = int(round(x0 * ow / W))
            oy1 = max(oy0 + 1, int(round(y1 * oh / H)))
            ox1 = max(ox0 + 1, int(round(x1 * ow / W)))
            f_up = F.interpolate(
                feats_batch[idx : idx + 1], size=(oy1 - oy0, ox1 - ox0), mode="bilinear", align_corners=False
            )[0]
            acc[:, oy0:oy1, ox0:ox1] += weight * f_up
            w_acc[:, oy0:oy1, ox0:ox1] += weight

        acc = acc / torch.clamp(w_acc, min=1e-6)
        return F.normalize(acc, dim=0)


def edge_aware_upsample_logits(
    rgb_u8: np.ndarray,
    logits_low: np.ndarray,
    out_hw: Tuple[int, int],
) -> np.ndarray:
    """Fast guided/edge-aware upsampling of [K, gh, gw] similarity maps to [K, H, W]."""
    H, W = out_hw
    K = logits_low.shape[0]
    # Use RGB luminance + color guidance at 256x256 for fast edge-preserving smoothing, then resize
    guide_s = cv2.resize(rgb_u8, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gray_s = cv2.cvtColor(guide_s, cv2.COLOR_RGB2GRAY)
    # Fast edge-preserving bilateral-like guided filter on each channel
    out = np.empty((K, H, W), dtype=np.float32)
    r = 4
    eps = 0.015
    mean_I = cv2.boxFilter(gray_s, -1, (2 * r + 1, 2 * r + 1))
    corr_I = cv2.boxFilter(gray_s * gray_s, -1, (2 * r + 1, 2 * r + 1))
    var_I = np.maximum(corr_I - mean_I * mean_I, 1e-6)

    for k in range(K):
        p = cv2.resize(logits_low[k], (256, 256), interpolation=cv2.INTER_LINEAR)
        mean_p = cv2.boxFilter(p, -1, (2 * r + 1, 2 * r + 1))
        corr_Ip = cv2.boxFilter(gray_s * p, -1, (2 * r + 1, 2 * r + 1))
        cov_Ip = corr_Ip - mean_I * mean_p
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1))
        mean_b = cv2.boxFilter(b, -1, (2 * r + 1, 2 * r + 1))
        q = mean_a * gray_s + mean_b
        out[k] = cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR)
    return out


class FastSamMaskPooler:
    """FastSAM instance mask generator + area-ordered Mask-Pooling boundary sharpener.

    Extracts crisp object contours (building roofs, roads, sidewalks, trees, cars,
    gas station canopies) in ~18 ms on RTX 4060 and pools dense ClearCLIP features /
    calibrated class logits inside each mask from large-to-small area so foreground
    structures never bleed into adjacent roads or terrain.
    """

    def __init__(
        self,
        weights_path: str = "FastSAM-s.pt",
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.70,
        device: str = "auto",
    ) -> None:
        from ultralytics import FastSAM

        self.model = FastSAM(weights_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        if device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    @torch.no_grad()
    def extract_masks(self, rgb_u8: np.ndarray, mask_hw: Tuple[int, int] = (256, 256)) -> np.ndarray:
        """Return boolean masks [M, mh, mw] sorted largest-to-smallest area (excluding >45% canvas)."""
        mh, mw = mask_hw
        res = self.model(
            rgb_u8[:, :, ::-1],  # ultralytics expects BGR ndarray
            device=self.device,
            retina_masks=True,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )
        if not res or res[0].masks is None or res[0].masks.data is None:
            return np.zeros((0, mh, mw), dtype=bool)
        masks_t = res[0].masks.data
        if masks_t.shape[1] != mh or masks_t.shape[2] != mw:
            masks_t = F.interpolate(masks_t.unsqueeze(1).float(), size=(mh, mw), mode="nearest").squeeze(1)
        masks = (masks_t > 0.5).cpu().numpy()
        areas = np.sum(masks, axis=(1, 2))
        max_area = int(0.45 * mh * mw)
        min_area = max(8, int(0.00015 * mh * mw))
        keep = (areas >= min_area) & (areas <= max_area)
        if not np.any(keep):
            return np.zeros((0, mh, mw), dtype=bool)
        masks = masks[keep]
        areas = areas[keep]
        # Largest -> smallest so smaller foreground objects (roofs, cars, trees) paint cleanly on top
        order = np.argsort(-areas)
        return masks[order]

    def pool_logits(
        self,
        logits_hw: np.ndarray,
        masks: np.ndarray,
        blend_alpha: float = 0.85,
    ) -> np.ndarray:
        """Sharpen [K, H, W] class logits via area-ordered FastSAM Mask-Pooling."""
        if masks.shape[0] == 0:
            return logits_hw
        K, H, W = logits_hw.shape
        mh, mw = masks.shape[1], masks.shape[2]
        # Pool at mask resolution (256x256) then resize crisply to (H, W)
        low = np.stack([cv2.resize(logits_hw[k], (mw, mh), interpolation=cv2.INTER_AREA) for k in range(K)], axis=0)
        out = low.copy()
        for m in masks:
            mean_k = np.mean(low[:, m], axis=1, keepdims=True)
            out[:, m] = blend_alpha * mean_k + (1.0 - blend_alpha) * out[:, m]
        return np.stack([cv2.resize(out[k], (W, H), interpolation=cv2.INTER_LINEAR) for k in range(K)], axis=0)

    def pool_dense_features(
        self,
        feat_grid_chw: np.ndarray,
        masks: np.ndarray,
        blend_alpha: float = 0.80,
    ) -> np.ndarray:
        """Sharpen [D, gh, gw] dense open-vocab feature grid via FastSAM Mask-Pooling."""
        if masks.shape[0] == 0:
            return feat_grid_chw
        D, gh, gw = feat_grid_chw.shape
        out = feat_grid_chw.copy()
        for m in masks:
            m_low = cv2.resize(m.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_AREA) > 0
            if not np.any(m_low):
                continue
            mean_f = np.mean(feat_grid_chw[:, m_low], axis=1, keepdims=True)
            norm = max(float(np.linalg.norm(mean_f)), 1e-6)
            mean_f = mean_f / norm
            out[:, m_low] = blend_alpha * mean_f + (1.0 - blend_alpha) * out[:, m_low]
        # Re-normalize per token
        norms = np.linalg.norm(out, axis=0, keepdims=True)
        return out / np.maximum(norms, 1e-6)
