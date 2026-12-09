"""Unit tests for the ROS-free holo_tile_streamer helpers."""

from __future__ import annotations

import unittest

import numpy as np

from holo_tile_streamer import (
    HoloTileStreamState,
    format_tile_frame_id,
    parse_tile_frame_id,
    tiles_for_xyz,
)


class TestTileFrameId(unittest.TestCase):
    def test_format_parse_round_trip_positive(self):
        frame = format_tile_frame_id("map", 1, 0, 0)
        self.assertEqual(frame, "map#g=1,tx=0,ty=0")
        self.assertEqual(parse_tile_frame_id(frame), ("map", 1, 0, 0))

    def test_format_parse_round_trip_negative_tx_ty(self):
        frame = format_tile_frame_id("map", 42, -3, -17)
        self.assertEqual(frame, "map#g=42,tx=-3,ty=-17")
        self.assertEqual(parse_tile_frame_id(frame), ("map", 42, -3, -17))

    def test_format_parse_round_trip_large_values(self):
        frame = format_tile_frame_id("world/origin", 123456, 999999, -999999)
        self.assertEqual(parse_tile_frame_id(frame), ("world/origin", 123456, 999999, -999999))

    def test_parse_plain_frame_id_falls_back(self):
        self.assertEqual(parse_tile_frame_id("map"), ("map", None, None, None))
        self.assertEqual(parse_tile_frame_id(""), ("", None, None, None))

    def test_parse_malformed_suffix_falls_back(self):
        malformed = [
            "map#g=1,tx=2",  # missing ty
            "map#g=1,tx=2,ty=3,extra=4",  # extra field
            "map#g=x,tx=2,ty=3",  # non-integer g
            "map#g=1,tx=2.5,ty=3",  # non-integer tx
            "map#g=1,tx=,ty=3",  # empty value
            "map#g=1,tx=2,ty=3#",  # stray '#'
            "#g=1,tx=2,ty=3",  # empty base frame
            "map#other=1,tx=2,ty=3",  # wrong key
            "map#g=1,tx=2,ty=3,tx=4",  # duplicate key
        ]
        for frame in malformed:
            with self.subTest(frame=frame):
                self.assertEqual(parse_tile_frame_id(frame), (frame, None, None, None))

    def test_parse_accepts_negative_generation(self):
        # Parsing is intentionally permissive; format_tile_frame_id enforces >= 1.
        self.assertEqual(
            parse_tile_frame_id("map#g=-2,tx=-1,ty=-1"), ("map", -2, -1, -1)
        )

    def test_invalid_base_frame_rejected(self):
        for base in ("", "#map", "map#tile", None, 3):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    format_tile_frame_id(base, 1, 0, 0)

    def test_invalid_generation_rejected(self):
        for generation in (0, -1, 1.5, "2", None, True):
            with self.subTest(generation=generation):
                with self.assertRaises(ValueError):
                    format_tile_frame_id("map", generation, 0, 0)


class TestTilesForXyz(unittest.TestCase):
    def test_empty_input_returns_empty_set(self):
        self.assertEqual(tiles_for_xyz(np.zeros((0, 3))), set())
        self.assertEqual(tiles_for_xyz(np.zeros((0, 2))), set())

    def test_single_tile(self):
        xyz = np.array([[0.0, 0.0, 1.0], [7.9, 7.9, 2.0]])
        self.assertEqual(tiles_for_xyz(xyz), {(0, 0)})

    def test_multi_tile_and_2d_input(self):
        xyz = np.array(
            [
                [0.0, 0.0],
                [7.9, 7.9],
                [8.0, 8.0],
                [16.1, 0.2],
                [0.5, 16.5],
            ]
        )
        self.assertEqual(tiles_for_xyz(xyz), {(0, 0), (1, 1), (2, 0), (0, 2)})

    def test_negative_coordinates_floor_toward_minus_infinity(self):
        xyz = np.array([[-0.1, -0.1], [-8.0, -8.0], [-8.1, -16.1]])
        self.assertEqual(tiles_for_xyz(xyz), {(-1, -1), (-2, -3)})

    def test_exact_boundaries(self):
        xyz = np.array(
            [
                [0.0, 0.0],
                [8.0, 8.0],
                [16.0, 16.0],
                [-8.0, 0.0],
                [0.0, -8.0],
            ]
        )
        self.assertEqual(tiles_for_xyz(xyz), {(0, 0), (1, 1), (2, 2), (-1, 0), (0, -1)})

    def test_custom_tile_size(self):
        xyz = np.array([[2.0, 2.0], [2.9, 0.0], [3.0, 0.0]])
        self.assertEqual(tiles_for_xyz(xyz, tile_m=3.0), {(0, 0), (1, 0)})

    def test_invalid_shape_raises(self):
        with self.assertRaises(ValueError):
            tiles_for_xyz(np.zeros((4, 1)))
        with self.assertRaises(ValueError):
            tiles_for_xyz(np.zeros(4))

    def test_invalid_tile_size_raises(self):
        for tile_m in (0.0, -8.0, float("inf"), float("nan")):
            with self.subTest(tile_m=tile_m):
                with self.assertRaises(ValueError):
                    tiles_for_xyz(np.zeros((1, 3)), tile_m=tile_m)


class TestHoloTileStreamState(unittest.TestCase):
    def test_initial_state(self):
        state = HoloTileStreamState()
        self.assertEqual(state.generation, 1)
        self.assertEqual(state.tile_m, 8.0)
        self.assertEqual(state.pending_count, 0)
        self.assertEqual(state.active_count, 0)
        self.assertEqual(
            state.stats(),
            {
                "generation": 1,
                "active_tiles": 0,
                "pending_dirty": 0,
                "pending_refresh": 0,
                "pending_deleted": 0,
            },
        )

    def test_invalid_tile_size_raises(self):
        for tile_m in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(tile_m=tile_m):
                with self.assertRaises(ValueError):
                    HoloTileStreamState(tile_m=tile_m)

    def test_mark_dirty_tracks_new_tiles(self):
        state = HoloTileStreamState()
        self.assertEqual(state.mark_dirty([(0, 0), (1, 0)]), 2)
        self.assertEqual(state.mark_dirty([(1, 0), (2, 0)]), 1)
        self.assertEqual(state.pending_count, 3)
        self.assertEqual(state.active_count, 3)
        self.assertEqual(state.stats()["pending_dirty"], 3)
        self.assertEqual(state.stats()["pending_deleted"], 0)

    def test_mark_dirty_normalizes_values(self):
        state = HoloTileStreamState()
        self.assertEqual(state.mark_dirty([(1.9, -2.9)]), 1)
        self.assertEqual(state.stats()["pending_dirty"], 1)
        self.assertEqual(state.pop_batch(1)[1], [(1, -2)])

    def test_deletion_overrides_dirty(self):
        state = HoloTileStreamState()
        state.mark_dirty([(0, 0), (1, 1)])
        self.assertEqual(state.mark_deleted([(0, 0)]), 1)
        self.assertEqual(state.pending_count, 2)  # one dirty + one deleted
        self.assertEqual(state.active_count, 1)
        self.assertEqual(state.stats()["pending_dirty"], 1)
        self.assertEqual(state.stats()["pending_deleted"], 1)

        generation, dirty, deleted = state.pop_batch(10)
        self.assertEqual(generation, 1)
        self.assertEqual(deleted, [(0, 0)])
        self.assertEqual(dirty, [(1, 1)])
        self.assertEqual(state.pending_count, 0)

    def test_mark_deleted_counts_new_deletions_only(self):
        state = HoloTileStreamState()
        self.assertEqual(state.mark_deleted([(0, 0), (1, 1)]), 2)
        self.assertEqual(state.mark_deleted([(0, 0)]), 0)
        self.assertEqual(state.stats()["pending_deleted"], 2)

    def test_dirty_reactivates_deleted_tile(self):
        state = HoloTileStreamState()
        state.mark_deleted([(3, 4)])
        self.assertEqual(state.mark_dirty([(3, 4)]), 1)
        self.assertEqual(state.pending_count, 1)
        self.assertEqual(state.active_count, 1)
        self.assertEqual(state.stats()["pending_deleted"], 0)
        _, dirty, deleted = state.pop_batch(1)
        self.assertEqual((dirty, deleted), ([(3, 4)], []))

    def test_generation_reset_clears_stale_state(self):
        state = HoloTileStreamState()
        state.mark_dirty([(0, 0), (1, 1)])
        state.mark_deleted([(9, 9)])
        self.assertEqual(state.generation, 1)

        generation = state.mark_generation_reset([(5, 5), (6, 6)])
        self.assertEqual(generation, 2)
        self.assertEqual(state.generation, 2)
        self.assertEqual(state.active_count, 2)
        self.assertEqual(state.pending_count, 2)
        self.assertEqual(state.stats()["pending_deleted"], 0)

        _, dirty, deleted = state.pop_batch(10)
        self.assertEqual(deleted, [])
        self.assertEqual(dirty, [(5, 5), (6, 6)])

    def test_request_full_resync_bumps_generation_and_queues_all_active(self):
        state = HoloTileStreamState()
        state.mark_dirty([(0, 0)])
        state.mark_deleted([(1, 1)])

        generation = state.request_full_resync([(-2, -2), (0, 0), (3, 3)])
        self.assertEqual(generation, 2)
        self.assertEqual(state.generation, 2)
        self.assertEqual(state.active_count, 3)
        self.assertEqual(state.pending_count, 3)

        _, dirty, deleted = state.pop_batch(10)
        self.assertEqual(deleted, [])
        self.assertEqual(dirty, [(-2, -2), (0, 0), (3, 3)])

        # A subsequent reset increments again and drops the previous active set.
        self.assertEqual(state.request_full_resync([(7, 7)]), 3)

    def test_pop_batch_requires_positive_max_tiles(self):
        state = HoloTileStreamState()
        for bad in (0, -1, 1.5, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    state.pop_batch(bad)

    def test_pop_batch_empty(self):
        state = HoloTileStreamState()
        self.assertEqual(state.pop_batch(5), (1, [], []))

    def test_pop_batch_deletes_first_and_respects_budget(self):
        state = HoloTileStreamState()
        state.mark_dirty([(0, 0), (1, 1), (2, 2)])
        state.mark_deleted([(10, 10), (-5, -5)])

        generation, dirty, deleted = state.pop_batch(3)
        self.assertEqual(generation, 1)
        self.assertEqual(len(dirty) + len(deleted), 3)
        self.assertEqual(deleted, [(-5, -5), (10, 10)])
        self.assertEqual(dirty, [(0, 0)])
        self.assertEqual(state.pending_count, 2)

        generation, dirty, deleted = state.pop_batch(2)
        self.assertEqual(generation, 1)
        self.assertEqual(deleted, [])
        self.assertEqual(dirty, [(1, 1), (2, 2)])
        self.assertEqual(state.pending_count, 0)

    def test_pop_batch_deleted_is_sorted_deterministically(self):
        state = HoloTileStreamState()
        state.mark_deleted([(2, 2), (-1, 3), (0, 0)])
        _, _, deleted = state.pop_batch(2)
        self.assertEqual(deleted, [(-1, 3), (0, 0)])
        _, _, deleted = state.pop_batch(1)
        self.assertEqual(deleted, [(2, 2)])

    def test_pop_batch_without_priority_sorts_by_tx_ty(self):
        state = HoloTileStreamState()
        state.mark_dirty([(2, 0), (-1, 5), (0, 3), (-1, 0)])
        _, dirty, _ = state.pop_batch(10)
        self.assertEqual(dirty, [(-1, 0), (-1, 5), (0, 3), (2, 0)])

    def test_pop_batch_nearest_first_around_priority(self):
        state = HoloTileStreamState()
        # Centres: (0,0) -> (4,4), (2,2) -> (20,20), (5,5) -> (44,44).
        state.mark_dirty([(5, 5), (2, 2), (0, 0)])

        _, dirty, _ = state.pop_batch(3, priority_xy=(4.0, 4.0))
        self.assertEqual(dirty, [(0, 0), (2, 2), (5, 5)])

        # Re-mark and request just the nearest tile.
        state.mark_dirty([(0, 0), (2, 2), (5, 5)])
        _, dirty, _ = state.pop_batch(1, priority_xy=(40.0, 40.0))
        self.assertEqual(dirty, [(5, 5)])

    def test_pop_batch_nearest_first_with_negative_tiles(self):
        state = HoloTileStreamState()
        # Centres: (-2,-2) -> (-12,-12), (0,0) -> (4,4), (2,1) -> (20,12).
        state.mark_dirty([(2, 1), (-2, -2), (0, 0)])
        _, dirty, _ = state.pop_batch(3, priority_xy=(-16.0, -16.0))
        self.assertEqual(dirty, [(-2, -2), (0, 0), (2, 1)])

    def test_pop_batch_distance_ties_break_by_tx_ty(self):
        state = HoloTileStreamState()
        # All four centres are exactly 8 m from (4, 4) in one axis.
        tiles = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        state.mark_dirty(tiles)
        _, dirty, _ = state.pop_batch(4, priority_xy=(4.0, 4.0))
        self.assertEqual(dirty, [(-1, 0), (0, -1), (0, 1), (1, 0)])

    def test_pop_batch_does_not_touch_recently_reactivated_tiles(self):
        state = HoloTileStreamState()
        state.mark_deleted([(0, 0)])
        state.mark_dirty([(0, 0)])
        state.mark_deleted([(1, 1)])
        _, dirty, deleted = state.pop_batch(10)
        self.assertEqual(dirty, [(0, 0)])
        self.assertEqual(deleted, [(1, 1)])

    def test_mark_inplace_refresh_preserves_generation_and_deletes_only_removed(self):
        state = HoloTileStreamState()
        state.mark_dirty([(0, 0), (1, 0), (2, 0)])
        state.pop_batch(10)
        self.assertEqual(state.generation, 1)
        self.assertEqual(state.pending_count, 0)

        # GNSS reassembly drops (2, 0), keeps (0, 0) and (1, 0), adds (3, 0).
        queued = state.mark_inplace_refresh([(0, 0), (1, 0), (3, 0)])
        self.assertEqual(state.generation, 1)
        self.assertEqual(queued, 3)
        self.assertEqual(state.active_count, 3)
        self.assertEqual(state.stats()["pending_dirty"], 0)
        self.assertEqual(state.stats()["pending_refresh"], 3)
        self.assertEqual(state.stats()["pending_deleted"], 1)

        gen, dirty, deleted = state.pop_batch(10)
        self.assertEqual(gen, 1)
        self.assertEqual(deleted, [(2, 0)])
        self.assertEqual(dirty, [(0, 0), (1, 0), (3, 0)])
        self.assertEqual(state.pending_count, 0)

    def test_mark_dirty_promotes_tile_out_of_refresh_lane(self):
        state = HoloTileStreamState()
        state.mark_inplace_refresh([(0, 0), (10, 10)])
        self.assertEqual(state.stats()["pending_refresh"], 2)
        self.assertEqual(state.stats()["pending_dirty"], 0)

        state.mark_dirty([(0, 0)])
        self.assertEqual(state.stats()["pending_dirty"], 1)
        self.assertEqual(state.stats()["pending_refresh"], 1)
        self.assertEqual(state.pending_count, 2)

    def test_dual_lane_pop_batch_prevents_starvation_of_historical_tiles(self):
        state = HoloTileStreamState(tile_m=8.0)
        # Historical map has 30 distant tiles plus 6 local tiles around the UAV.
        distant = [(i, 0) for i in range(-30, 0)]
        local = [(i, 0) for i in range(100, 106)]
        state.mark_inplace_refresh(distant + local)

        seen_distant: set[tuple[int, int]] = set()
        uav_xy = (103 * 8.0, 4.0)
        # Simulate continuous 10 Hz LiDAR re-dirtying all 6 local tiles every tick
        # with a batch size of 8: without dual-lane fairness, local tiles would
        # consume most/all slots; with dual-lane fairness, distant tiles drain fast.
        for _ in range(10):
            state.mark_dirty(local)
            _, batch, deleted = state.pop_batch(8, priority_xy=uav_xy)
            self.assertEqual(deleted, [])
            self.assertLessEqual(len(batch), 8)
            for tile in batch:
                if tile[0] < 0:
                    seen_distant.add(tile)

        self.assertEqual(seen_distant, set(distant))
        self.assertEqual(state.stats()["pending_refresh"], 0)


if __name__ == "__main__":
    unittest.main()
