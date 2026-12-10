#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate downward-looking airborne LiDAR scan patterns for LivoxPointsPlugin.

The generated CSV files contain exactly three comma-separated numeric columns
and no header::

    time_s,azimuth_deg,zenith_deg

LivoxPointsPlugin's CsvReader reads these columns as float values and applies::

    azimuth = azimuth_deg * pi / 180
    zenith  = zenith_deg  * pi / 180 - pi / 2
    ray_s   = Rz(azimuth) @ Ry(zenith) @ [1, 0, 0]^T
            = [cos(az)cos(zen), sin(az)cos(zen), -sin(zen)]^T

With the LiDAR mounted at rpy=[0, +pi/2, 0] in base_link, the sensor axes map
as follows: sensor +X -> base -Z (down), sensor +Y -> base +Y (cross-track),
sensor +Z -> base +X (along-track).  Consequently:

* azimuth_deg in [-35.2, +35.2] gives an exact 70.4 deg cross-track HFOV.
* zenith_deg = 90 + pitch_deg, where pitch_deg is the along-track elevation
  offset from nadir.

Two patterns are produced:

1. aerial_l2_repetitive.csv
   70.4 deg x 3.0 deg four-line interleaved linear scan.  Every 6000-point
   sub-period covers the full cross-track and along-track angular ranges, so
   every 6000-point sliding window satisfies >= 70 deg HFOV.

2. aerial_l2_nonrepetitive.csv
   70.4 deg x 75.0 deg rose-petal scan.  The rose pattern has a 3000-point
   period; a phase advance is applied every 6000-point block so the pattern
   precesses rather than repeating exactly.  Every 6000-point sliding window
   still contains at least one complete 3000-point rose period and therefore
   covers >= 70 deg cross-track and >= 70 deg along-track.

Default output directory:
    <callis_sim>/models/callis/lidar

Usage:
    python3 generate_aerial_lidar_patterns.py
    python3 generate_aerial_lidar_patterns.py --output-dir /tmp/lidar
    python3 generate_aerial_lidar_patterns.py --num-points 240000
    python3 generate_aerial_lidar_patterns.py --verify

The script always performs the verification after generating the CSV files.
``--verify`` verifies existing files without regenerating them.  Only the
Python standard library and NumPy are required.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Fixed scan/geometry constants
# ---------------------------------------------------------------------------

AZIMUTH_LIMIT_DEG = 35.2          # +/- gives 70.4 deg cross-track HFOV
REPETITIVE_PITCH_LIMIT_DEG = 1.5  # +/- gives 3.0 deg along-track VFOV
NONREPETITIVE_PITCH_LIMIT_DEG = 37.5  # +/- gives 75.0 deg along-track VFOV

PERIOD_POINTS = 6000              # zero-to-zero scan period used by the task
DEFAULT_NUM_POINTS = 60000        # 10 periods spanning one 0.1 s cycle
DEFAULT_CYCLE_HZ = 10.0
DEFAULT_HEIGHT_M = 100.0
DEFAULT_WINDOW_POINTS = 6000

REPETITIVE_FILENAME = "aerial_l2_repetitive.csv"
NONREPETITIVE_FILENAME = "aerial_l2_nonrepetitive.csv"

DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "models" / "callis_m400" / "lidar"
)

# Golden angle (radians), used to precess successive non-repetitive blocks.
GOLDEN_ANGLE_RAD = math.pi * (3.0 - math.sqrt(5.0))
ROSE_PETALS = 5

# Mounting rotation rpy=[0, +pi/2, 0].  It is written explicitly instead of
# using scipy so that the script remains standard-library + NumPy only.
SENSOR_TO_BASE = np.array(
    [
        [0.0, 0.0, 1.0],   # base +X (along-track) = sensor +Z
        [0.0, 1.0, 0.0],   # base +Y (cross-track) = sensor +Y
        [-1.0, 0.0, 0.0],  # base +Z (up)        = -sensor +X
    ],
    dtype=np.float64,
)


class VerificationError(RuntimeError):
    """Raised when an input CSV cannot be parsed or validated."""


# ---------------------------------------------------------------------------
# Pattern generation
# ---------------------------------------------------------------------------


def _periodic_repetitive_block() -> np.ndarray:
    """Return one 6000-point, four-line interleaved linear-scan block.

    The block is sampled line-interleaved: for every one of the 1500
    cross-track positions, the four along-track lines are emitted.  Even
    lines sweep left-to-right and odd lines sweep right-to-left, producing a
    boustrophedon-like four-line pattern.  Each line covers the complete
    [-35.2, +35.2] azimuth range.
    """
    n_lines = 4
    points_per_line = PERIOD_POINTS // n_lines
    if points_per_line * n_lines != PERIOD_POINTS:
        raise ValueError("PERIOD_POINTS must be divisible by the number of lines")

    azimuth_step = np.linspace(
        -AZIMUTH_LIMIT_DEG, AZIMUTH_LIMIT_DEG, points_per_line, dtype=np.float64
    )
    pitch_lines = np.linspace(
        -REPETITIVE_PITCH_LIMIT_DEG,
        REPETITIVE_PITCH_LIMIT_DEG,
        n_lines,
        dtype=np.float64,
    )

    block = np.empty((PERIOD_POINTS, 2), dtype=np.float64)
    for line in range(n_lines):
        indices = slice(line, PERIOD_POINTS, n_lines)
        block[indices, 0] = azimuth_step if line % 2 == 0 else azimuth_step[::-1]
        block[indices, 1] = pitch_lines[line]
    return block


def generate_repetitive(num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate azimuth/pitch for the repetitive 70.4 deg x 3.0 deg pattern."""
    block = _periodic_repetitive_block()
    repeats = int(math.ceil(num_points / PERIOD_POINTS))
    tiled = np.tile(block, (repeats, 1))[:num_points]
    return tiled[:, 0].copy(), tiled[:, 1].copy()


def _rose_block(block_index: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return one 6000-point rose-petal block with a block-dependent phase.

    The raw curve is a five-petal rose in the two angular tangent-like
    coordinates:

        r(u)     = cos(5u)
        cross(u) = r(u) sin(u)
        along(u) = r(u) cos(u)

    For odd petal counts the rose repeats after pi radians, i.e. after 3000
    of the 6000 samples.  Positive and negative lobes are normalized
    independently to exactly +/-35.2 deg and +/-37.5 deg respectively.  A
    golden-angle phase advance per block makes successive blocks precess.
    """

    def signed_normalize(values: np.ndarray, limit_deg: float) -> np.ndarray:
        """Map the positive and negative lobes to exactly +/-limit_deg."""
        positive_peak = float(np.max(values))
        negative_peak = float(-np.min(values))
        if positive_peak <= 0.0 or negative_peak <= 0.0:
            raise RuntimeError("degenerate rose-petal normalization")

        normalized = np.empty_like(values)
        positive = values >= 0.0
        normalized[positive] = limit_deg * values[positive] / positive_peak
        normalized[~positive] = limit_deg * values[~positive] / negative_peak
        return normalized

    u = (
        2.0 * math.pi * np.arange(PERIOD_POINTS, dtype=np.float64) / PERIOD_POINTS
        + block_index * GOLDEN_ANGLE_RAD
    )
    radius = np.cos(ROSE_PETALS * u)
    raw_cross = radius * np.sin(u)
    raw_along = radius * np.cos(u)

    cross = signed_normalize(raw_cross, AZIMUTH_LIMIT_DEG)
    along = signed_normalize(raw_along, NONREPETITIVE_PITCH_LIMIT_DEG)
    return cross, along


def generate_nonrepetitive(num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate azimuth/pitch for the precessing rose-petal pattern."""
    azimuth = np.empty(num_points, dtype=np.float64)
    pitch = np.empty(num_points, dtype=np.float64)

    full_blocks, remainder = divmod(num_points, PERIOD_POINTS)
    for block_index in range(full_blocks):
        start = block_index * PERIOD_POINTS
        cross, along = _rose_block(block_index)
        azimuth[start : start + PERIOD_POINTS] = cross
        pitch[start : start + PERIOD_POINTS] = along

    if remainder:
        start = full_blocks * PERIOD_POINTS
        cross, along = _rose_block(full_blocks)
        azimuth[start:] = cross[:remainder]
        pitch[start:] = along[:remainder]

    return azimuth, pitch


def build_zenith(pitch_deg: np.ndarray) -> np.ndarray:
    """Convert along-track pitch offset to the CSV zenith column."""
    return 90.0 + pitch_deg


def time_vector(num_points: int, cycle_hz: float) -> np.ndarray:
    """Uniform timestamps across one 1/cycle_hz scan cycle (endpoint excluded)."""
    cycle_s = 1.0 / cycle_hz
    return np.arange(num_points, dtype=np.float64) * (cycle_s / num_points)


def write_csv(
    path: Path,
    time_s: np.ndarray,
    azimuth_deg: np.ndarray,
    zenith_deg: np.ndarray,
) -> None:
    """Write a headerless, three-column CSV with exactly %.6f formatting."""
    data = np.column_stack((time_s, azimuth_deg, zenith_deg))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        str(path),
        data,
        fmt="%.6f",
        delimiter=",",
        header="",
        comments="",
        newline="\n",
    )


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def parse_numeric_csv(path: Path) -> np.ndarray:
    """Parse a headerless three-column numeric CSV and reject text headers.

    Returns an (N, 3) float64 array.  Empty lines, comment/text lines, wrong
    column counts, NaN/Inf values, and non-monotonic timestamps are errors.
    """
    if not path.is_file():
        raise VerificationError(f"文件不存在: {path}")

    rows: List[Tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                raise VerificationError(f"{path.name}:{line_number}: 存在空行")

            fields = line.split(",")
            if len(fields) != 3:
                raise VerificationError(
                    f"{path.name}:{line_number}: 期望 3 列, 实际 {len(fields)} 列"
                )

            try:
                values = tuple(float(field) for field in fields)
            except ValueError as exc:
                if line_number == 1:
                    raise VerificationError(
                        f"{path.name}:1: 首行不是纯数值，疑似文本表头/注释: {line!r}"
                    ) from exc
                raise VerificationError(
                    f"{path.name}:{line_number}: 非数值字段: {line!r}"
                ) from exc

            if not all(math.isfinite(value) for value in values):
                raise VerificationError(
                    f"{path.name}:{line_number}: 包含 NaN 或 Inf"
                )
            rows.append(values)  # type: ignore[arg-type]

    if not rows:
        raise VerificationError(f"{path.name}: 文件为空")

    data = np.asarray(rows, dtype=np.float64)
    if data.shape[1] != 3:
        raise VerificationError(f"{path.name}: 列数不是 3")

    if np.any(np.diff(data[:, 0]) < -1e-12):
        raise VerificationError(f"{path.name}: time_s 非单调不减")

    return data


def world_geometry(
    azimuth_deg: np.ndarray,
    zenith_deg: np.ndarray,
    height_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rotate rays to base_link and return world angles and ground coordinates.

    Returns
    -------
    cross_track_deg:
        Bearing around the downward axis in the ground plane, measured from
        base +X toward base +Y.  This is the world-frame cross-track HFOV
        coordinate.
    along_track_deg:
        Bearing around the downward axis in the ground plane, measured from
        nadir toward base +X.  This is the world-frame along-track coordinate.
    x_ground, y_ground:
        Ground intersection coordinates at the given AGL height.
    """
    azimuth = np.radians(azimuth_deg)
    zenith = np.radians(zenith_deg) - 0.5 * math.pi

    cos_zenith = np.cos(zenith)
    rays_sensor = np.column_stack(
        (
            np.cos(azimuth) * cos_zenith,
            np.sin(azimuth) * cos_zenith,
            -np.sin(zenith),
        )
    )
    rays_base = rays_sensor @ SENSOR_TO_BASE.T

    depth = -rays_base[:, 2]
    if np.any(depth <= 1e-12):
        raise VerificationError("存在不朝下的射线，无法与 100 m 地面求交")

    cross_track = np.degrees(np.arctan2(rays_base[:, 1], depth))
    along_track = np.degrees(np.arctan2(rays_base[:, 0], depth))
    x_ground = height_m * rays_base[:, 0] / depth
    y_ground = height_m * rays_base[:, 1] / depth
    return cross_track, along_track, x_ground, y_ground


def sliding_extrema(
    values: np.ndarray, window: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """O(N) sliding-window minima/maxima using monotonic deques."""
    n = values.size
    count = n - window + 1
    if count <= 0:
        raise VerificationError(
            f"窗口长度 {window} 大于样本数 {n}"
        )

    minima = np.empty(count, dtype=np.float64)
    maxima = np.empty(count, dtype=np.float64)
    min_indices = np.empty(count, dtype=np.int64)
    max_indices = np.empty(count, dtype=np.int64)

    min_deque: deque = deque()
    max_deque: deque = deque()

    for index in range(n):
        value = float(values[index])

        while min_deque and values[min_deque[-1]] >= value:
            min_deque.pop()
        min_deque.append(index)

        while max_deque and values[max_deque[-1]] <= value:
            max_deque.pop()
        max_deque.append(index)

        left = index - window + 1
        while min_deque and min_deque[0] < left:
            min_deque.popleft()
        while max_deque and max_deque[0] < left:
            max_deque.popleft()

        if left >= 0:
            minima[left] = values[min_deque[0]]
            maxima[left] = values[max_deque[0]]
            min_indices[left] = min_deque[0]
            max_indices[left] = max_deque[0]

    return minima, maxima, min_indices, max_indices


def min_window_span(
    values: np.ndarray, window: int
) -> Tuple[float, int, int, int]:
    """Return minimum (max-min) span over all windows and its location."""
    minima, maxima, min_idx, max_idx = sliding_extrema(values, window)
    spans = maxima - minima
    worst = int(np.argmin(spans))
    return (
        float(spans[worst]),
        worst,
        int(min_idx[worst]),
        int(max_idx[worst]),
    )


def min_window_range(
    values: np.ndarray, window: int
) -> Tuple[float, int]:
    """Return minimum (max-min) range over all windows and window start."""
    minima, maxima, _, _ = sliding_extrema(values, window)
    ranges = maxima - minima
    worst = int(np.argmin(ranges))
    return float(ranges[worst]), worst


def verify_csv(
    path: Path,
    window_points: int,
    height_m: float,
    require_along_fov: bool,
) -> Dict[str, object]:
    """Validate one CSV against the task's coverage requirements."""
    data = parse_numeric_csv(path)
    num_points = int(data.shape[0])
    if num_points < window_points:
        raise VerificationError(
            f"样本数 {num_points} 小于窗口长度 {window_points}"
        )

    azimuth = data[:, 1]
    zenith = data[:, 2]
    pitch = zenith - 90.0

    (
        cross_track,
        along_track,
        x_ground,
        y_ground,
    ) = world_geometry(azimuth, zenith, height_m)

    cross_span, cross_start, cross_min_i, cross_max_i = min_window_span(
        cross_track, window_points
    )
    width_span, width_start = min_window_range(y_ground, window_points)
    along_span, along_start, _, _ = min_window_span(
        along_track, window_points
    )
    pitch_span, pitch_start = min_window_range(pitch, window_points)

    cross_ok = cross_span >= 70.0
    width_ok = width_span >= 140.0
    along_ok = along_span >= 70.0
    pitch_ok = pitch_span >= 70.0

    checks: List[Tuple[str, bool, str]] = [
        ("CSV 无表头且为纯数字 3 列", True, "通过"),
        ("time_s 单调不减", True, f"{data[0, 0]:.6f} .. {data[-1, 0]:.6f} s"),
        (
            "任意连续窗口跨航向张角",
            cross_ok,
            f"{cross_span:.6f} deg >= 70.0 deg",
        ),
        (
            "100 m 地面扫幅宽度",
            width_ok,
            f"{width_span:.6f} m >= 140.0 m",
        ),
    ]
    if require_along_fov:
        checks.append(
            (
                "任意连续窗口纵向张角",
                bool(along_ok and pitch_ok),
                f"world {along_span:.6f} deg / pitch {pitch_span:.6f} deg "
                ">= 70.0 deg",
            )
        )

    passed = all(check[1] for check in checks)
    return {
        "path": path,
        "num_points": num_points,
        "num_windows": num_points - window_points + 1,
        "window_points": window_points,
        "time_start": float(data[0, 0]),
        "time_end": float(data[-1, 0]),
        "azimuth_min": float(np.min(azimuth)),
        "azimuth_max": float(np.max(azimuth)),
        "pitch_min": float(np.min(pitch)),
        "pitch_max": float(np.max(pitch)),
        "cross_span": cross_span,
        "cross_start": cross_start,
        "cross_min_index": cross_min_i,
        "cross_max_index": cross_max_i,
        "width_span": width_span,
        "width_start": width_start,
        "along_span": along_span,
        "along_start": along_start,
        "pitch_span": pitch_span,
        "pitch_start": pitch_start,
        "require_along_fov": require_along_fov,
        "checks": checks,
        "passed": passed,
    }


def print_verification_summary(kind: str, result: Dict[str, object]) -> None:
    """Print a compact, human-readable verification report."""
    path = result["path"]
    assert isinstance(path, Path)

    print(f"\n[{kind}] {path.name}")
    print(
        f"  文件: {path}\n"
        f"  行数: {result['num_points']} | 列数: 3 | 表头: 无 | "
        f"时间: {result['time_start']:.6f} .. {result['time_end']:.6f} s"
    )
    print(
        f"  窗口: {result['window_points']} 点 x {result['num_windows']} 个连续窗口"
    )
    print(
        f"  横向范围: [{result['azimuth_min']:.6f}, "
        f"{result['azimuth_max']:.6f}] deg | "
        f"纵向 pitch 范围: [{result['pitch_min']:.6f}, "
        f"{result['pitch_max']:.6f}] deg"
    )
    print(
        f"  最小跨航向张角(世界系): {result['cross_span']:.6f} deg "
        f"(要求 >= 70.0, 最差窗口起点 {result['cross_start']})"
    )
    print(
        f"  最小 100 m 地面扫幅: {result['width_span']:.6f} m "
        f"(要求 >= 140.0, 最差窗口起点 {result['width_start']})"
    )

    if result["require_along_fov"]:
        print(
            f"  最小纵向张角(世界系/俯仰): {result['along_span']:.6f} / "
            f"{result['pitch_span']:.6f} deg "
            f"(要求 >= 70.0, 最差窗口起点 {result['along_start']})"
        )
    else:
        print(
            f"  纵向张角(世界系/俯仰, 记录): {result['along_span']:.6f} / "
            f"{result['pitch_span']:.6f} deg"
        )

    print("  检查项:")
    for name, ok, detail in result["checks"]:  # type: ignore[union-attr]
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print(f"  结论: {'PASS' if result['passed'] else 'FAIL'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and verify 70.4 deg HFOV downward-looking airborne LiDAR "
            "CSV patterns for LivoxPointsPlugin."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the two generated CSV files",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=DEFAULT_NUM_POINTS,
        help="Number of rows per output file (default covers 0.1 s at 10 Hz)",
    )
    parser.add_argument(
        "--window-points",
        type=int,
        default=DEFAULT_WINDOW_POINTS,
        help="Sliding-window length used by verification",
    )
    parser.add_argument(
        "--cycle-hz",
        type=float,
        default=DEFAULT_CYCLE_HZ,
        help="Scan-cycle rate used to construct time_s",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=DEFAULT_HEIGHT_M,
        help="AGL height in metres used for ground-swath verification",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify existing CSV files (do not regenerate)",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Generate files but skip the automatic verification",
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.num_points < PERIOD_POINTS:
        parser.error(
            f"--num-points must be >= {PERIOD_POINTS} to guarantee a full period"
        )
    if args.window_points < 1:
        parser.error("--window-points must be positive")
    if args.window_points > args.num_points:
        parser.error("--window-points must be <= --num-points")
    if args.cycle_hz <= 0.0:
        parser.error("--cycle-hz must be positive")
    if args.height <= 0.0:
        parser.error("--height must be positive")
    if args.verify and args.skip_verify:
        parser.error("--verify and --skip-verify are mutually exclusive")


def generate_all(args: argparse.Namespace) -> List[Path]:
    output_dir: Path = args.output_dir
    cycle_s = 1.0 / args.cycle_hz
    timestamps = time_vector(args.num_points, args.cycle_hz)

    azimuth_rep, pitch_rep = generate_repetitive(args.num_points)
    zenith_rep = build_zenith(pitch_rep)
    repetitive_path = output_dir / REPETITIVE_FILENAME
    write_csv(repetitive_path, timestamps, azimuth_rep, zenith_rep)

    azimuth_nonrep, pitch_nonrep = generate_nonrepetitive(args.num_points)
    zenith_nonrep = build_zenith(pitch_nonrep)
    nonrepetitive_path = output_dir / NONREPETITIVE_FILENAME
    write_csv(nonrepetitive_path, timestamps, azimuth_nonrep, zenith_nonrep)

    print("[生成] 高空下视机载激光雷达扫描 CSV")
    print(f"  输出目录: {output_dir.resolve()}")
    print(
        f"  点数: {args.num_points} | 周期: {cycle_s:.6f} s "
        f"({args.cycle_hz:g} Hz) | 每 {PERIOD_POINTS} 点重复一次"
    )
    print(
        f"  {repetitive_path.name}: 70.4 deg x 3.0 deg, "
        "4 线交错线性扫描"
    )
    print(
        f"  {nonrepetitive_path.name}: 70.4 deg x 75.0 deg, "
        "5 瓣玫瑰花扫描 + 分块相位进动"
    )
    return [repetitive_path, nonrepetitive_path]


def verify_all(
    args: argparse.Namespace, files: Sequence[Path]
) -> bool:
    all_passed = True
    for path in files:
        require_along = path.name == NONREPETITIVE_FILENAME
        kind = "非重复玫瑰花瓣" if require_along else "重复线扫"
        try:
            result = verify_csv(
                path,
                window_points=args.window_points,
                height_m=args.height,
                require_along_fov=require_along,
            )
            print_verification_summary(kind, result)
            all_passed = all_passed and bool(result["passed"])
        except VerificationError as exc:
            print(f"\n[{kind}] {path.name}\n  [FAIL] {exc}")
            all_passed = False
    return all_passed


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)

    output_dir: Path = args.output_dir
    files = [
        output_dir / REPETITIVE_FILENAME,
        output_dir / NONREPETITIVE_FILENAME,
    ]

    if args.verify:
        print("[自检模式] 仅验证现有 CSV，不重新生成")
        return 0 if verify_all(args, files) else 1

    try:
        generated = generate_all(args)
    except OSError as exc:
        print(f"[错误] 写入 CSV 失败: {exc}", file=sys.stderr)
        return 1

    if args.skip_verify:
        print("\n[自检] 已通过 --skip-verify 跳过")
        return 0

    print("\n[自检] 对生成文件执行窗口覆盖验证")
    return 0 if verify_all(args, generated) else 1


if __name__ == "__main__":
    raise SystemExit(main())