#!/usr/bin/env python3
"""Section 5.2: fixed-size CD-center voxels, population CDF and CV.

Requires numpy; plotting additionally requires matplotlib.
Input: existing cd_centers_*_frame-*_timestep-*.data files, whose first
line contains xlo/xhi/ylo/yhi/zlo/zhi and remaining rows contain id x y z.

Reproduces the original voxel assignment: d = min(initial box lengths)/10,
current lower box bounds as origin, direct floor(L/d), complete voxels only,
and no periodic wrapping of centers. Boundary exclusions and floating-point
floor effects are intentionally preserved. This script does not extract CD
centers from atomic trajectories. Strain is computed from Lx/Lx0 - 1, so no
stress file is needed. CV uses the population standard deviation (ddof=0).

Example:
  python analyze_cd_voxels.py --input-dir /path/to/cd_centers_from_lammpstrj
"""
import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np

FRAME = re.compile(r"_frame-(\d+)_timestep-(\d+)\.data$")


def read_centers(path):
    with path.open() as stream:
        bounds = dict(re.findall(r"(xlo|xhi|ylo|yhi|zlo|zhi)=([^\s]+)", next(stream)))
        box = tuple(float(bounds[key]) for key in ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi"))
        coords = []
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split()
            coords.append(tuple(map(float, fields[1:4])))
    return box, coords


def voxelize(box, coords, d):
    """Original assignment, including boundary exclusion and direct floor."""
    lower = (box[0], box[2], box[4])
    lengths = tuple(box[2*j+1] - box[2*j] for j in range(3))
    shape = tuple(max(1, int(math.floor(length / d))) for length in lengths)
    upper = tuple(lower[j] + shape[j] * d for j in range(3))
    nx, ny, nz = shape
    counts = np.zeros((nz, ny, nx), dtype=np.int32)
    dropped = 0
    for point in coords:
        if any(point[j] < lower[j] or point[j] >= upper[j] for j in range(3)):
            dropped += 1
            continue
        ix, iy, iz = (min(shape[j]-1, max(0, int((point[j]-lower[j]) // d))) for j in range(3))
        counts[iz, iy, ix] += 1
    return counts, dropped


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows, frequencies, outdir, targets):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    selected = sorted({min(range(len(rows)), key=lambda i: abs(rows[i]["strain"]-target)) for target in targets})
    max_count = max(len(f) for f in frequencies)
    for i in selected:
        frequency = np.pad(frequencies[i], (0, max_count-len(frequencies[i])))
        ax.plot(np.arange(max_count), np.cumsum(frequency)/rows[i]["n_voxels"], label=f"strain={rows[i]['strain']:.3f}")
    ax.set(xlabel="Number of CD centers per voxel", ylabel="Cumulative fraction of voxels", ylim=(0, 1.05))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "cdf_selected_strains.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(6.2, 6), sharex=True)
    strain = [r["strain"] for r in rows]
    for ax, key, label in zip(axes, ("mean", "cv"), ("Mean CD count per voxel", "Coefficient of variation")):
        ax.plot(strain, [r[key] for r in rows])
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Engineering strain")
    fig.tight_layout()
    fig.savefig(outdir / "population_mean_cv.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("voxel_results"))
    parser.add_argument("--div", type=int, default=10, help="Initial shortest box edge divided by this value")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--selected-strains", type=float, nargs="+", default=[0, 0.5, 1, 1.5, 2])
    args = parser.parse_args()
    if args.div < 1:
        parser.error("--div must be positive")
    files = sorted((p for p in args.input_dir.glob("cd_centers_*_frame-*_timestep-*.data") if FRAME.search(p.name)), key=lambda p: int(FRAME.search(p.name)[1]))
    baseline = [p for p in files if int(FRAME.search(p.name)[1]) == 0]
    if len(baseline) != 1:
        parser.error("Input must contain exactly one frame-0 baseline; use one trajectory per directory")
    if len({int(FRAME.search(p.name)[1]) for p in files}) != len(files):
        parser.error("Duplicate frame indices; use one trajectory per directory")
    box0, _ = read_centers(baseline[0])
    lengths0 = [box0[2*j+1]-box0[2*j] for j in range(3)]
    d = min(lengths0)/args.div
    if d <= 0:
        parser.error("Initial box lengths must be positive")
    rows, frequencies = [], []
    for path in files:
        frame, timestep = map(int, FRAME.search(path.name).groups())
        box, coords = read_centers(path)
        counts, dropped = voxelize(box, coords, d)
        values = counts.ravel().astype(float)
        mean, std = float(values.mean()), float(values.std())
        rows.append(dict(frame=frame, timestep=timestep, strain=(box[1]-box[0])/lengths0[0]-1,
                         voxel_edge_A=d, nx=counts.shape[2], ny=counts.shape[1], nz=counts.shape[0],
                         n_voxels=counts.size, n_cd_total=len(coords), n_cd_kept=int(counts.sum()),
                         n_cd_dropped=dropped, mean=mean, std=std, cv=std/mean if mean else 0.0))
        frequencies.append(np.bincount(counts.ravel()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "voxel_metrics_by_strain.csv", rows)
    cdf_rows = []
    for row, frequency in zip(rows, frequencies):
        cumulative = 0
        for number in range(max(len(f) for f in frequencies)):
            count = int(frequency[number]) if number < len(frequency) else 0
            cumulative += count
            cdf_rows.append(dict(frame=row["frame"], strain=row["strain"], cd_number=number,
                                 frequency=count, probability=count/row["n_voxels"], cdf=cumulative/row["n_voxels"]))
    write_csv(args.output_dir / "cdf_by_strain.csv", cdf_rows)
    if not args.no_plots:
        plot_results(rows, frequencies, args.output_dir, args.selected_strains)
    print(f"Processed {len(rows)} frames; fixed voxel edge = {d:.14f} A; output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
