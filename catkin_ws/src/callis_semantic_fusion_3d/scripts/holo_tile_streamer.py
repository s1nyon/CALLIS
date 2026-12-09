"""ROS-free helpers for incremental 8 m x 8 m tile streaming.

This module is shared between the high-altitude and low-altitude profiles.
It deliberately depends only on the Python standard library and NumPy so it
can be unit-tested without a ROS installation.
"""

from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np

__all__ = [
    "format_tile_frame_id",
    "parse_tile_frame_id",
    "tiles_for_xyz",
    "HoloTileStreamState",
]

_INT_RE = re.compile(r"-?\d+")


def _validate_tile_m(tile_m: float) -> float:
    """Return ``tile_m`` as a float, raising ValueError when invalid."""
    try:
        value = float(tile_m)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tile_m must be a positive finite number, got {tile_m!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"tile_m must be a positive finite number, got {tile_m!r}")
    return value


def format_tile_frame_id(base_frame: str, generation: int, tx: int, ty: int) -> str:
    """Build a tile-qualified frame id such as ``map#g=1,tx=0,ty=0``.

    ``base_frame`` must be a non-empty string without ``#`` (that character
    is reserved for the tile suffix).  ``generation`` must be >= 1.
    """
    if not isinstance(base_frame, str) or not base_frame:
        raise ValueError("base_frame must be a non-empty string")
    if "#" in base_frame:
        raise ValueError("base_frame must not contain '#'")
    if isinstance(generation, bool) or not isinstance(generation, (int, np.integer)):
        raise ValueError("generation must be an integer >= 1")
    if int(generation) < 1:
        raise ValueError("generation must be >= 1")
    return f"{base_frame}#g={int(generation)},tx={int(tx)},ty={int(ty)}"


def parse_tile_frame_id(frame_id: str) -> tuple[str, int | None, int | None, int | None]:
    """Parse a tile-qualified frame id.

    Non-tile frame ids (those that do not contain ``#g=``) and malformed tile
    suffixes are returned unchanged with ``(None, None, None)`` metadata.
    """
    fallback = (frame_id, None, None, None)
    if not isinstance(frame_id, str) or "#g=" not in frame_id:
        return fallback

    base_frame, _, suffix = frame_id.partition("#")
    # '#' is reserved by the format, so a base frame containing one (or an
    # empty base frame) cannot be a valid tile frame id.
    if not base_frame or not suffix.startswith("g="):
        return fallback

    fields: dict[str, int] = {}
    for part in suffix.split(","):
        key, sep, value = part.partition("=")
        if not sep or key in fields:
            return fallback
        if _INT_RE.fullmatch(value) is None:
            return fallback
        fields[key] = int(value)

    if set(fields) != {"g", "tx", "ty"}:
        return fallback
    return base_frame, fields["g"], fields["tx"], fields["ty"]


def tiles_for_xyz(xyz: np.ndarray, tile_m: float = 8.0) -> set[tuple[int, int]]:
    """Return the unique ``(tx, ty)`` tiles occupied by an ``(N, >=2)`` array."""
    tile_m = _validate_tile_m(tile_m)

    points = np.asarray(xyz)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(f"xyz must have shape (N, >=2), got {points.shape}")
    if points.shape[0] == 0:
        return set()

    tx = np.floor(points[:, 0] / tile_m).astype(np.int64)
    ty = np.floor(points[:, 1] / tile_m).astype(np.int64)
    return {(int(x), int(y)) for x, y in zip(tx, ty)}


class HoloTileStreamState:
    """Bookkeeping for incremental dirty/deleted tile streaming.

    A generation identifies the state of the RViz display.  When the display
    (re)starts, :meth:`request_full_resync` bumps the generation and marks all
    active tiles dirty so the late joiner receives a complete snapshot.
    """

    def __init__(self, tile_m: float = 8.0):
        self._tile_m = _validate_tile_m(tile_m)
        self._generation = 1
        self._dirty: set[tuple[int, int]] = set()
        self._refresh: set[tuple[int, int]] = set()
        self._active: set[tuple[int, int]] = set()
        self._deleted: set[tuple[int, int]] = set()

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def tile_m(self) -> float:
        return self._tile_m

    @property
    def pending_count(self) -> int:
        return len(self._dirty) + len(self._refresh) + len(self._deleted)

    @property
    def active_count(self) -> int:
        return len(self._active)

    def mark_dirty(self, tiles: Iterable[tuple[int, int]]) -> int:
        """Mark tiles dirty/active and un-delete them.

        Returns the number of tiles that were not already dirty.
        """
        newly_dirty = 0
        for tx, ty in tiles:
            key = (int(tx), int(ty))
            if key not in self._dirty:
                newly_dirty += 1
            self._dirty.add(key)
            self._refresh.discard(key)
            self._active.add(key)
            self._deleted.discard(key)
        return newly_dirty

    def mark_deleted(self, tiles: Iterable[tuple[int, int]]) -> int:
        """Mark tiles deleted and remove them from dirty/active.

        Returns the number of tiles that were not already deleted.
        """
        newly_deleted = 0
        for tx, ty in tiles:
            key = (int(tx), int(ty))
            if key not in self._deleted:
                newly_deleted += 1
            self._dirty.discard(key)
            self._refresh.discard(key)
            self._active.discard(key)
            self._deleted.add(key)
        return newly_deleted

    def mark_inplace_refresh(self, active_tiles: Iterable[tuple[int, int]]) -> int:
        """Queue every active tile for smooth in-place refresh without wiping RViz.

        Unlike :meth:`mark_generation_reset`, this keeps ``generation`` unchanged
        so RViz never calls ``clearAllTiles()`` during periodic GNSS submap
        reassembly; only genuinely removed tiles are scheduled for deletion, and
        all surviving/new tiles update in place via the anti-starvation refresh
        lane. Returns the number of tiles queued for refresh.
        """
        new_active = {(int(tx), int(ty)) for tx, ty in active_tiles}
        removed = self._active - new_active
        if removed:
            self.mark_deleted(removed)
        self._active = new_active
        for key in new_active:
            self._deleted.discard(key)
        self._dirty.intersection_update(new_active)
        self._refresh = new_active - self._dirty
        return len(self._refresh) + len(self._dirty)

    def mark_generation_reset(self, active_tiles: Iterable[tuple[int, int]]) -> int:
        """Bump the generation, drop stale deletes, and queue every active tile."""
        self._generation += 1
        self._deleted.clear()
        self._dirty.clear()
        self._active = {(int(tx), int(ty)) for tx, ty in active_tiles}
        self._refresh = set(self._active)
        return self._generation

    def request_full_resync(self, active_tiles: Iterable[tuple[int, int]]) -> int:
        """Reset state for a late-joining or restarted RViz display."""
        return self.mark_generation_reset(active_tiles)

    def pop_batch(
        self,
        max_tiles: int,
        priority_xy: tuple[float, float] | None = None,
    ) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
        """Pop at most ``max_tiles`` updates with anti-starvation dual-lane fairness.

        Deletes are drained first. Remaining budget is split fairly between
        live ``_dirty`` tiles (nearest ``priority_xy``) and ``_refresh`` backfill
        tiles (deterministic round-robin/sorted order) so continuous local LiDAR
        updates around the UAV can never starve distant historical tiles.
        """
        if (
            isinstance(max_tiles, bool)
            or not isinstance(max_tiles, (int, np.integer))
            or int(max_tiles) < 1
        ):
            raise ValueError("max_tiles must be an integer >= 1")
        max_tiles = int(max_tiles)

        generation = self._generation

        deleted_sorted = sorted(self._deleted)
        deleted_batch = deleted_sorted[:max_tiles]
        for key in deleted_batch:
            self._deleted.discard(key)

        remaining = max_tiles - len(deleted_batch)
        dirty_batch: list[tuple[int, int]] = []
        if remaining > 0 and (self._dirty or self._refresh):
            def _order_by_priority(keys: set[tuple[int, int]]) -> list[tuple[int, int]]:
                if priority_xy is None:
                    return sorted(keys)
                px = float(priority_xy[0])
                py = float(priority_xy[1])

                def _distance_sq(key: tuple[int, int]) -> float:
                    cx = (key[0] + 0.5) * self._tile_m
                    cy = (key[1] + 0.5) * self._tile_m
                    return (cx - px) ** 2 + (cy - py) ** 2

                return sorted(keys, key=lambda key: (_distance_sq(key), key))

            if self._dirty and self._refresh:
                # Guarantee at least half the batch advances historical backfill
                # while keeping live UAV-adjacent tiles responsive every tick.
                live_quota = max(1, remaining // 2)
                refresh_quota = remaining - live_quota
                live_pick = _order_by_priority(self._dirty)[:live_quota]
                refresh_pick = sorted(self._refresh)[:refresh_quota]
                # If either lane had fewer items than its quota, give leftover to the other.
                leftover = remaining - len(live_pick) - len(refresh_pick)
                if leftover > 0:
                    if len(self._dirty) > len(live_pick):
                        extra = _order_by_priority(self._dirty)[len(live_pick):len(live_pick) + leftover]
                        live_pick.extend(extra)
                    elif len(self._refresh) > len(refresh_pick):
                        extra = sorted(self._refresh)[len(refresh_pick):len(refresh_pick) + leftover]
                        refresh_pick.extend(extra)
                for key in live_pick:
                    self._dirty.discard(key)
                for key in refresh_pick:
                    self._refresh.discard(key)
                dirty_batch = live_pick + refresh_pick
            elif self._dirty:
                dirty_batch = _order_by_priority(self._dirty)[:remaining]
                for key in dirty_batch:
                    self._dirty.discard(key)
            else:
                dirty_batch = _order_by_priority(self._refresh)[:remaining]
                for key in dirty_batch:
                    self._refresh.discard(key)

        return generation, dirty_batch, deleted_batch

    def stats(self) -> dict:
        """Return a snapshot of the streamer bookkeeping."""
        return {
            "generation": self._generation,
            "active_tiles": len(self._active),
            "pending_dirty": len(self._dirty),
            "pending_refresh": len(self._refresh),
            "pending_deleted": len(self._deleted),
        }