"""Unit tests for the shared holographic visualization palette helpers."""

from __future__ import annotations

import unittest

import numpy as np

from holo_viz_palette import (
    HOLO_ELEVATION_COLORS,
    HOLO_ELEVATION_STOPS,
    HOLO_SEMANTIC_PALETTE,
    VIZ_STYLES,
    level_z_coordinates,
    sample_trajectory_beads,
    style_viz_colors,
)


class TestPaletteConstants(unittest.TestCase):
    def test_styles_and_palette_shape(self):
        self.assertEqual(
            VIZ_STYLES, ("solid", "holo_semantic", "holo_elevation")
        )
        self.assertEqual(HOLO_SEMANTIC_PALETTE.shape, (256, 3))
        self.assertEqual(HOLO_SEMANTIC_PALETTE.dtype, np.uint8)
        self.assertEqual(HOLO_ELEVATION_COLORS.shape, (6, 3))
        self.assertEqual(HOLO_ELEVATION_COLORS.dtype, np.float32)
        self.assertEqual(HOLO_ELEVATION_STOPS.dtype, np.float32)
        np.testing.assert_array_equal(
            HOLO_ELEVATION_STOPS,
            np.array([0.00, 0.16, 0.36, 0.60, 0.82, 1.00], np.float32),
        )

    def test_known_palette_entries_and_default_fill(self):
        expected = {
            0: (38, 60, 88),
            1: (36, 162, 255),
            2: (255, 184, 42),
            3: (26, 228, 138),
            4: (110, 232, 112),
            5: (182, 128, 255),
            6: (148, 106, 68),
            7: (255, 68, 96),
            8: (196, 224, 252),
        }
        for index, color in expected.items():
            self.assertEqual(tuple(HOLO_SEMANTIC_PALETTE[index]), color)
        self.assertEqual(tuple(HOLO_SEMANTIC_PALETTE[255]), (38, 60, 88))


class TestLevelZCoordinates(unittest.TestCase):
    def test_without_transform_uses_source_z(self):
        xyz = np.array(
            [[1.0, 2.0, 3.0], [-1.0, 0.5, -0.25]], dtype=np.float64
        )
        result = level_z_coordinates(xyz)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, xyz[:, 2], rtol=1e-7, atol=1e-7)

    def test_tilted_pitch_transform(self):
        theta = np.deg2rad(20.0)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        transform = np.eye(4, dtype=np.float32)
        transform[1, 1] = cos_t
        transform[1, 2] = -sin_t
        transform[2, 1] = sin_t
        transform[2, 2] = cos_t
        transform[:3, 3] = (1.0, 2.0, 3.0)

        xyz = np.array(
            [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-2.0, 0.5, 4.0]],
            dtype=np.float32,
        )
        expected = xyz[:, 1] * sin_t + xyz[:, 2] * cos_t + 3.0
        result = level_z_coordinates(xyz, transform)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_empty_cloud(self):
        empty = np.empty((0, 3), dtype=np.float32)
        result = level_z_coordinates(empty)
        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.dtype, np.float32)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            level_z_coordinates(np.zeros((3,), dtype=np.float32))
        with self.assertRaises(ValueError):
            level_z_coordinates(np.zeros((2, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            level_z_coordinates(
                np.zeros((1, 3), dtype=np.float32), np.eye(3)
            )
        with self.assertRaises(ValueError):
            level_z_coordinates(
                np.zeros((1, 3), dtype=np.float32), np.eye(4)[:3]
            )
        with self.assertRaises(ValueError):
            level_z_coordinates(
                np.empty((0, 3), dtype=np.float32), np.eye(3)
            )


class TestStyleVizColors(unittest.TestCase):
    def test_solid_passthrough(self):
        xyz = np.array([[0.0, 0.0, 2.0], [1.0, 2.0, 3.0]], np.float32)
        base = np.array([[1, 2, 3], [250, 251, 252]], dtype=np.uint8)
        result = style_viz_colors(xyz, base, style="solid")
        np.testing.assert_array_equal(result, base)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(result.flags.c_contiguous)

    def test_empty_cloud_for_every_style(self):
        empty_xyz = np.empty((0, 3), dtype=np.float32)
        empty_colors = np.empty((0, 3), dtype=np.uint8)
        empty_labels = np.empty((0,), dtype=np.uint8)
        for style in VIZ_STYLES:
            result = style_viz_colors(
                empty_xyz,
                empty_colors,
                labels=empty_labels,
                style=style,
            )
            self.assertEqual(result.shape, (0, 3))
            self.assertEqual(result.dtype, np.uint8)
            self.assertTrue(result.flags.c_contiguous)

    def test_semantic_class_colors_at_ground(self):
        labels = np.arange(9, dtype=np.uint8)
        xyz = np.tile(np.array([0.0, 0.0, -0.5], np.float32), (9, 1))
        base = np.zeros((9, 3), dtype=np.uint8)
        result = style_viz_colors(
            xyz, base, labels=labels, style="holo_semantic"
        )
        expected = np.array(
            [
                (20, 31, 46),    # unknown, 0.52 gain
                (36, 162, 255),  # road, 1.00 gain
                (158, 114, 26),  # building, 0.62 gain (balanced for additive overlap)
                (23, 205, 124),  # vegetation, 0.90 gain
                (106, 223, 108), # grass, 0.96 gain
                (175, 123, 245), # sidewalk, 0.96 gain
                (92, 66, 42),    # terrain, 0.62 gain
                (255, 68, 96),   # vehicle, 1.00 gain
                (125, 143, 161), # other, 0.64 gain
            ],
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(result, expected)

    def test_unknown_is_dimmer_at_ground_and_brighter_at_elevation(self):
        base = np.zeros((2, 3), dtype=np.uint8)
        labels = np.array([0, 0], dtype=np.uint8)
        xyz = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 12.0]], np.float32)
        result = style_viz_colors(
            xyz, base, labels=labels, style="holo_semantic"
        )
        np.testing.assert_array_equal(result[0], (20, 31, 46))
        np.testing.assert_array_equal(result[1], (47, 74, 109))
        self.assertTrue(np.all(result[1] > result[0]))

    def test_building_brighter_at_roofline(self):
        xyz = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 10.0]], np.float32)
        base = np.zeros((2, 3), dtype=np.uint8)
        labels = np.array([2, 2], dtype=np.uint8)
        result = style_viz_colors(
            xyz, base, labels=labels, style="holo_semantic"
        )
        np.testing.assert_array_equal(result[0], (158, 114, 26))
        self.assertTrue(np.all(result[1] >= result[0]))
        self.assertGreater(int(result[1].sum()), int(result[0].sum()))
        self.assertGreaterEqual(int(result[1, 0]), 210)

    def test_vehicle_remains_vivid(self):
        xyz = np.array([[0.0, 0.0, 6.0], [0.0, 0.0, -0.5]], np.float32)
        base = np.zeros((2, 3), dtype=np.uint8)
        labels = np.array([7, 7], dtype=np.uint8)
        result = style_viz_colors(
            xyz, base, labels=labels, style="holo_semantic"
        )
        self.assertGreaterEqual(int(result[0, 0]), 250)
        self.assertLess(int(result[0, 1]), 100)
        self.assertLess(int(result[0, 2]), 120)
        self.assertTrue(np.all(result[0] >= result[1]))

    def test_labels_none_uses_chroma_boosted_base_colors(self):
        xyz = np.array([[0.0, 0.0, -0.5]], np.float32)
        base = np.array([[100, 150, 200]], dtype=np.uint8)
        result = style_viz_colors(
            xyz, base, labels=None, style="holo_semantic"
        )
        np.testing.assert_array_equal(result, np.array([[70, 120, 170]]))

    def test_elevation_ramp_endpoints_and_segment_transitions(self):
        t_values = np.concatenate(
            (
                HOLO_ELEVATION_STOPS,
                (HOLO_ELEVATION_STOPS[:-1] + HOLO_ELEVATION_STOPS[1:])
                / 2.0,
            )
        ).astype(np.float32)
        z_values = -0.5 + t_values * (12.0 - -0.5)
        xyz = np.column_stack(
            (np.zeros_like(z_values), np.zeros_like(z_values), z_values)
        )
        base = np.zeros((t_values.size, 3), dtype=np.uint8)
        result = style_viz_colors(
            xyz, base, style="holo_elevation"
        )

        stop_count = HOLO_ELEVATION_STOPS.size
        expected_stops = np.round(HOLO_ELEVATION_COLORS).astype(np.uint8)
        np.testing.assert_array_equal(result[:stop_count], expected_stops)

        mids = result[stop_count:]
        for index in range(stop_count - 1):
            left = HOLO_ELEVATION_COLORS[index]
            right = HOLO_ELEVATION_COLORS[index + 1]
            lower = np.floor(np.minimum(left, right)) - 1.0
            upper = np.ceil(np.maximum(left, right)) + 1.0
            self.assertTrue(np.all(mids[index] >= lower))
            self.assertTrue(np.all(mids[index] <= upper))

        # Out-of-range heights clamp to the first and last ramp colours.
        clamp_xyz = np.array(
            [[0.0, 0.0, -5.0], [0.0, 0.0, 30.0]], dtype=np.float32
        )
        clamped = style_viz_colors(
            clamp_xyz,
            np.zeros((2, 3), dtype=np.uint8),
            style="holo_elevation",
        )
        np.testing.assert_array_equal(clamped[0], expected_stops[0])
        np.testing.assert_array_equal(clamped[1], expected_stops[-1])

    def test_validation_errors(self):
        xyz = np.zeros((2, 3), dtype=np.float32)
        base = np.zeros((2, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            style_viz_colors(xyz, base, style="unknown")
        with self.assertRaises(ValueError):
            style_viz_colors(np.zeros((2, 2)), base)
        with self.assertRaises(ValueError):
            style_viz_colors(np.zeros((2, 3)), np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            style_viz_colors(xyz, base, labels=np.array([0, 1, 2]))
        with self.assertRaises(ValueError):
            style_viz_colors(xyz, base, labels=np.array([[0], [1]]))


class TestSampleTrajectoryBeads(unittest.TestCase):
    def test_empty_and_single_point(self):
        empty = sample_trajectory_beads(
            np.empty((0, 3), dtype=np.float32), spacing_m=2.0
        )
        self.assertEqual(empty.shape, (0, 3))
        self.assertEqual(empty.dtype, np.float32)

        single = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        result = sample_trajectory_beads(single, spacing_m=2.0)
        np.testing.assert_array_equal(result, single)
        self.assertEqual(result.shape, (1, 3))
        self.assertEqual(result.dtype, np.float32)
        self.assertFalse(np.shares_memory(result, single))

    def test_duplicate_points_are_ignored(self):
        trajectory = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 4.0],
                [0.0, 0.0, 4.0],
                [0.0, 0.0, 8.0],
            ],
            dtype=np.float32,
        )
        result = sample_trajectory_beads(trajectory, spacing_m=2.0)
        expected = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 4.0],
             [0.0, 0.0, 6.0], [0.0, 0.0, 8.0]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(result, expected, atol=1e-6)
        self.assertEqual(result.shape, (5, 3))
        self.assertTrue(result.flags.c_contiguous)

    def test_multi_segment_linear_interpolation(self):
        trajectory = np.array(
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 4.0, 0.0]],
            dtype=np.float32,
        )
        result = sample_trajectory_beads(trajectory, spacing_m=2.0)
        expected = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 1.0, 0.0],
                [3.0, 3.0, 0.0],
                [3.0, 4.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(result, expected, atol=1e-6)
        self.assertEqual(result.shape, (5, 3))

    def test_endpoint_inclusion_rule(self):
        # Final endpoint is less than 0.35 * spacing beyond the last sample.
        trajectory_short = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 8.5]], dtype=np.float32
        )
        short = sample_trajectory_beads(trajectory_short, spacing_m=2.0)
        np.testing.assert_allclose(
            short[:, 2], np.array([0.0, 2.0, 4.0, 6.0, 8.0]), atol=1e-6
        )
        self.assertEqual(short.shape, (5, 3))

        # The endpoint is far enough beyond the last sample to be appended.
        trajectory_long = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 9.0]], dtype=np.float32
        )
        long = sample_trajectory_beads(trajectory_long, spacing_m=2.0)
        np.testing.assert_allclose(
            long[:, 2],
            np.array([0.0, 2.0, 4.0, 6.0, 8.0, 9.0]),
            atol=1e-6,
        )
        self.assertEqual(long.shape, (6, 3))

        # An exact multiple must not append a duplicate endpoint.
        trajectory_exact = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 8.0]], dtype=np.float32
        )
        exact = sample_trajectory_beads(
            trajectory_exact, spacing_m=2.0
        )
        self.assertEqual(exact.shape, (5, 3))
        self.assertAlmostEqual(float(exact[-1, 2]), 8.0, places=6)

        # One regular sample plus the endpoint when spacing exceeds length.
        short_segment = sample_trajectory_beads(
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], np.float32),
            spacing_m=4.0,
        )
        np.testing.assert_allclose(
            short_segment, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]]),
            atol=1e-6,
        )

    def test_zero_length_trajectory_returns_first_point(self):
        trajectory = np.array(
            [[2.0, 3.0, 4.0], [2.0, 3.0, 4.0], [2.0, 3.0, 4.0]],
            dtype=np.float32,
        )
        result = sample_trajectory_beads(trajectory, spacing_m=1.0)
        np.testing.assert_array_equal(
            result, np.array([[2.0, 3.0, 4.0]], dtype=np.float32)
        )

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            sample_trajectory_beads(np.zeros((3,), dtype=np.float32))
        with self.assertRaises(ValueError):
            sample_trajectory_beads(np.zeros((2, 2), dtype=np.float32))
        for spacing in (0.0, -1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                sample_trajectory_beads(
                    np.zeros((2, 3), dtype=np.float32), spacing_m=spacing
                )


if __name__ == "__main__":
    unittest.main()