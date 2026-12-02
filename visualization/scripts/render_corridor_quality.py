#!/usr/bin/env python3
"""Compare recorded raw, registered, and semantic coverage on the same road grid."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def read_geometry(path):
    with path.open() as stream:
        if stream.readline().strip() != 'ply' or stream.readline().strip() != 'format ascii 1.0':
            raise ValueError('Expected Callis ASCII geometry PLY')
        for line in stream:
            if line.strip() == 'end_header':
                return np.loadtxt(stream, usecols=(0, 1, 2))
    raise ValueError('Missing PLY header')


def diagnose(run, raw_file, out):
    baseline = json.loads((run / 'evaluation/semantic_map/semantic_map_coverage.json').read_text())
    ref = baseline['route_reference']
    xmin, xmax, ymin, ymax = ref['full_evaluation_bounds_m']
    cell = ref['grid_cell_m']
    ix = np.arange(np.floor(xmin/cell), np.ceil(xmax/cell), dtype=int)
    iy = np.arange(np.floor(ymin/cell), np.ceil(ymax/cell), dtype=int)
    x, y = np.meshgrid((ix + .5)*cell, (iy + .5)*cell)
    reference = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)

    def counts(points, half=ref['ground_band_half_width_m']):
        px, py, pz = points.T
        keep = ((px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)
                & (np.abs(pz - ref['map_ground_z_m']) <= half))
        bx, by = np.floor(points[keep, :2]/cell).astype(int).T
        grid = np.zeros(x.shape, dtype=int)
        inside = (bx <= ix[-1]) & (by <= iy[-1])
        np.add.at(grid, (by[inside]-iy[0], bx[inside]-ix[0]), 1)
        return grid

    raw = np.load(raw_file)
    geom = read_geometry(run / 'geometry_export/fast_lio_registered.ply')
    sem = np.load(run / 'semantic_fusion/unet_v1_3d/semantic_unet_v1.npz')
    xyz, labels, obs = sem['xyz'], sem['label'], sem['observation_count']
    grids = {'raw': counts(raw['xyz']), 'registered': counts(geom), 'fusion': counts(xyz),
             'road': counts(xyz[labels == 1]), 'registered_wide_z': counts(geom, .5)}
    gap_info = json.loads((run / 'evaluation/semantic_map/coverage_gaps/coverage_gaps.json').read_text())
    lo, hi = gap_info['longest_gap_below_threshold']['x_range_m']
    stats = {}
    for name, mask in [('corridor', reference), ('gap', reference & (x >= lo) & (x < hi))]:
        stats[name] = {k: int(np.count_nonzero(v[mask])) for k, v in grids.items()}
        stats[name]['reference'] = int(mask.sum())
        stats[name]['raw_hits'] = int(grids['raw'][mask].sum())
    official = baseline['full_corridor_coverage']
    for metric, key in [('fusion', 'geometry_ground_cells'), ('road', 'semantic_road_cells'), ('reference', 'reference_cells')]:
        if stats['corridor'][metric] != official[key]:
            raise ValueError(f'Grid mismatch for {metric}')
    unknown = labels == 0
    rejected = np.sum([sem[k] for k in ('unknown_observation_count', 'ignore_observation_count',
                       'low_confidence_observation_count', 'unsupported_observation_count')], axis=0)
    stats['unknown'] = {k: int(np.sum(unknown & mask)) for k, mask in {
        'no_recorded_projection': (obs == 0) & (rejected == 0),
        'only_rejected': (obs == 0) & (rejected > 0), 'one_accepted': obs == 1,
        'two_or_more_accepted': obs >= 2}.items()}
    stats['raw_scans'] = int(raw['scans'])
    stats['pose_rejected_points'] = int(raw['rejected_pose_points'])
    stats['gap_x_m'] = [lo, hi]
    stats['run'] = run.name
    stats['reference'] = ref
    out.mkdir(parents=True, exist_ok=False)
    (out / 'metrics.json').write_text(json.dumps(stats, indent=2) + '\n')
    np.savez_compressed(out / 'grids.npz', **grids, x=x, y=y, reference=reference)
    trajectory = np.genfromtxt(run / 'logs/fast_lio_trajectory_errors.csv', delimiter=',', names=True)
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    extent = [ix[0]*cell, (ix[-1]+1)*cell, iy[0]*cell, (iy[-1]+1)*cell]
    for ax, key, title in zip(axes, grids, ['Raw LiDAR  /  Gazebo poses', 'FAST-LIO  /  5 cm geometry',
                                             'Fusion  /  10 cm geometry', 'Fusion  /  Road label']):
        ax.imshow(np.ma.masked_where(~reference, grids[key] > 0), extent=extent, origin='lower',
                  cmap=ListedColormap(['#e9ecee', '#197d74']), vmin=0, vmax=1, interpolation='nearest')
        ax.plot(trajectory['truth_x_m'], trajectory['truth_y_m'], color='#8a432a', lw=.8)
        for edge in [lo, hi]:
            ax.axvline(edge, color='#282d37', ls='--', lw=.85)
        ax.set_title(title, loc='left', fontsize=11, fontweight='bold')
        ax.set_ylabel('Y (m)')
    axes[-1].set_xlabel('World X (m)   |   teal: observed cell     grey: no support     brown: flown track')
    fig.suptitle(f"{ref['road_name']}   /   Ground coverage at {cell:.2f} m resolution", fontsize=16)
    fig.savefig(out / 'coverage.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'raw_file', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    diagnose(args.run, args.raw_file, args.output)
