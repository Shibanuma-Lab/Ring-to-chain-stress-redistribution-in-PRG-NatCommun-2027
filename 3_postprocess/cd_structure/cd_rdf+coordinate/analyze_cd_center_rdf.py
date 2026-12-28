#!/usr/bin/env python3

"""
Calculate CD-CD RDF and CD-CD coordination number from CD center files.

Input center files must contain:
  # Box dimensions: xlo=... xhi=... ylo=... yhi=... zlo=... zhi=...
  cd_id x y z

Outputs:
  cd_center_rdf/cd_cd_rdf_by_frame.csv
  cd_center_rdf/cd_cd_coordination_by_frame.csv
  cd_center_rdf/cd_cd_rdf_selected.png
  cd_center_rdf/cd_cd_coordination_vs_strain.png
"""

import argparse
import csv
import glob
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--center-pattern",
        default="cd_centers_from_lammpstrj/cd_centers_*.data",
    )
    parser.add_argument(
        "--thermo-csv",
        default="interaction_wise_thermo_from_log.csv",
        help="CSV containing Step and v_strain. Run analyze_interaction_wise_stress.py first.",
    )
    parser.add_argument("--outdir", default="cd_center_rdf")
    parser.add_argument("--dr", type=float, default=0.25)
    parser.add_argument("--rmax", type=float, default=80.0)
    parser.add_argument("--coord-cut", type=float, default=None)
    parser.add_argument("--selected-strains", default="0,0.5,1.0,1.5,2.0")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def parse_float_list(text):
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def infer_frame_and_timestep(path):
    name = os.path.basename(path)
    frame_match = re.search(r"frame-(\d+)", name)
    timestep_match = re.search(r"timestep-(\d+)", name)
    segment_match = re.search(r"segment-(\d+)", name)

    frame = int(frame_match.group(1)) if frame_match else None
    timestep = int(timestep_match.group(1)) if timestep_match else None
    segment = int(segment_match.group(1)) if segment_match else None

    if frame is None:
        frame = segment
    if timestep is None and segment is not None:
        timestep = segment * 500
    if frame is None:
        frame = 0
    if timestep is None:
        timestep = frame
    return frame, timestep


def read_strain_by_timestep(path):
    if not os.path.exists(path):
        return {}

    strain_by_step = {}
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        if "Step" not in reader.fieldnames or "v_strain" not in reader.fieldnames:
            return {}
        for row in reader:
            strain_by_step[int(float(row["Step"]))] = float(row["v_strain"])
    return strain_by_step


def nearest_strain_for_timestep(strain_by_step, timestep):
    if not strain_by_step:
        return timestep * 1.0e-5
    if timestep in strain_by_step:
        return strain_by_step[timestep]
    nearest = min(strain_by_step, key=lambda step: abs(step - timestep))
    return strain_by_step[nearest]


def read_box_and_coords(path):
    with open(path, "r") as f:
        first = f.readline().strip()
        tokens = first.replace("#", "").replace("Box", "").replace("dimensions:", "").split()
        values = {}
        for token in tokens:
            if "=" in token:
                key, value = token.split("=", 1)
                values[key] = float(value)

        origin = np.array([values["xlo"], values["ylo"], values["zlo"]], dtype=np.float64)
        box = np.array(
            [
                values["xhi"] - values["xlo"],
                values["yhi"] - values["ylo"],
                values["zhi"] - values["zlo"],
            ],
            dtype=np.float64,
        )
        coords = []
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 4:
                continue
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return origin, box, np.asarray(coords, dtype=np.float64)


def rdf_for_frame(origin, box, coords, r_edges):
    rmax = float(r_edges[-1])
    half_min_box = 0.5 * float(np.min(box))
    if rmax > half_min_box:
        raise ValueError(f"rmax={rmax:g} exceeds half the shortest box length={half_min_box:g}")

    shifted = (coords - origin) % box
    tree = cKDTree(shifted, boxsize=box)
    pairs = tree.query_pairs(rmax, output_type="ndarray")
    if len(pairs) == 0:
        counts = np.zeros(len(r_edges) - 1, dtype=np.int64)
    else:
        delta = shifted[pairs[:, 0]] - shifted[pairs[:, 1]]
        delta -= box * np.rint(delta / box)
        distances = np.linalg.norm(delta, axis=1)
        counts, _ = np.histogram(distances, bins=r_edges)

    n = len(coords)
    volume = float(np.prod(box))
    density = n / volume
    shell_volume = (4.0 / 3.0) * math.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)
    g_r = (2.0 * counts) / (n * density * shell_volume)
    coordination_cumulative = np.cumsum((2.0 * counts) / n)
    return counts, g_r, coordination_cumulative


def first_minimum_cutoff(r_mid, g_r):
    search = (r_mid >= 5.0) & (r_mid <= 30.0)
    if not np.any(search):
        return 15.0

    search_indices = np.where(search)[0]
    peak_index = search_indices[np.argmax(g_r[search_indices])]
    after_peak = np.where((r_mid > r_mid[peak_index]) & (r_mid <= min(45.0, r_mid[-1])))[0]
    if len(after_peak) < 3:
        return float(r_mid[min(peak_index + 1, len(r_mid) - 1)])
    return float(r_mid[after_peak[np.argmin(g_r[after_peak])]])


def first_peak_cutoff(r_mid, g_r):
    search = (r_mid >= 5.0) & (r_mid <= 30.0)
    if not np.any(search):
        return 15.0
    search_indices = np.where(search)[0]
    peak_index = search_indices[np.argmax(g_r[search_indices])]
    return float(r_mid[peak_index])


def write_outputs(outdir, rdf_rows, coord_rows):
    outdir.mkdir(parents=True, exist_ok=True)

    rdf_path = outdir / "cd_cd_rdf_by_frame.csv"
    with rdf_path.open("w", newline="") as f:
        fields = ["frame", "timestep", "strain", "r", "count", "g_r", "coordination_cumulative"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rdf_rows)

    coord_path = outdir / "cd_cd_coordination_by_frame.csv"
    with coord_path.open("w", newline="") as f:
        fields = [
            "frame",
            "timestep",
            "strain",
            "n_cd",
            "lx",
            "ly",
            "lz",
            "r_cut_first_minimum",
            "coordination_first_minimum",
            "r_cut_first_peak",
            "coordination_first_peak",
            "r_cut",
            "coordination",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(coord_rows)

    return rdf_path, coord_path


def make_plots(outdir, rdf_rows, coord_rows, selected_strains, rmax):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_frame = {}
    for row in rdf_rows:
        item = by_frame.setdefault(row["frame"], {"strain": row["strain"], "r": [], "g": []})
        item["r"].append(row["r"])
        item["g"].append(row["g_r"])

    selected_frames = []
    for target in selected_strains:
        nearest = min(coord_rows, key=lambda row: abs(row["strain"] - target))
        selected_frames.append(nearest["frame"])

    plt.figure(figsize=(6.0, 4.2))
    for frame in selected_frames:
        item = by_frame[frame]
        plt.plot(item["r"], item["g"], lw=1.5, label=f"strain={item['strain']:.3f}")
    plt.xlabel("CD-center distance, r (A)")
    plt.ylabel("g_CD-CD(r)")
    plt.xlim(0.0, rmax)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outdir / "cd_cd_rdf_selected.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6.0, 4.2))
    plt.plot(
        [row["strain"] for row in coord_rows],
        [row["coordination_first_minimum"] for row in coord_rows],
        lw=1.8,
        label="to first minimum",
    )
    plt.plot(
        [row["strain"] for row in coord_rows],
        [row["coordination_first_peak"] for row in coord_rows],
        lw=1.8,
        label="to first peak",
    )
    plt.xlabel("Strain")
    plt.ylabel("CD-CD coordination number")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outdir / "cd_cd_coordination_vs_strain.png", dpi=300)
    plt.close()


def main():
    args = parse_args()
    selected_strains = parse_float_list(args.selected_strains)
    outdir = Path(args.outdir)

    paths = sorted(glob.glob(args.center_pattern), key=lambda path: infer_frame_and_timestep(path))
    if not paths:
        raise ValueError(f"No center files matched {args.center_pattern}")

    strain_by_step = read_strain_by_timestep(args.thermo_csv)
    r_edges = np.arange(0.0, args.rmax + args.dr, args.dr)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])

    coord_cut_first_minimum = args.coord_cut
    if coord_cut_first_minimum is None:
        origin0, box0, coords0 = read_box_and_coords(paths[0])
        _, g0, _ = rdf_for_frame(origin0, box0, coords0, r_edges)
        coord_cut_first_minimum = first_minimum_cutoff(r_mid, g0)
        coord_cut_first_peak = first_peak_cutoff(r_mid, g0)
    else:
        origin0, box0, coords0 = read_box_and_coords(paths[0])
        _, g0, _ = rdf_for_frame(origin0, box0, coords0, r_edges)
        coord_cut_first_peak = first_peak_cutoff(r_mid, g0)

    cutoff_bin_first_minimum = int(
        np.searchsorted(r_edges, coord_cut_first_minimum, side="right") - 1
    )
    cutoff_bin_first_minimum = max(
        0, min(cutoff_bin_first_minimum, len(r_mid) - 1)
    )
    cutoff_bin_first_peak = int(
        np.searchsorted(r_edges, coord_cut_first_peak, side="right") - 1
    )
    cutoff_bin_first_peak = max(0, min(cutoff_bin_first_peak, len(r_mid) - 1))

    rdf_rows = []
    coord_rows = []
    for path in paths:
        frame, timestep = infer_frame_and_timestep(path)
        strain = nearest_strain_for_timestep(strain_by_step, timestep)
        origin, box, coords = read_box_and_coords(path)
        counts, g_r, coordination_cumulative = rdf_for_frame(origin, box, coords, r_edges)
        coord_rows.append(
            {
                "frame": frame,
                "timestep": timestep,
                "strain": strain,
                "n_cd": len(coords),
                "lx": float(box[0]),
                "ly": float(box[1]),
                "lz": float(box[2]),
                "r_cut_first_minimum": coord_cut_first_minimum,
                "coordination_first_minimum": float(
                    coordination_cumulative[cutoff_bin_first_minimum]
                ),
                "r_cut_first_peak": coord_cut_first_peak,
                "coordination_first_peak": float(
                    coordination_cumulative[cutoff_bin_first_peak]
                ),
                "r_cut": coord_cut_first_minimum,
                "coordination": float(
                    coordination_cumulative[cutoff_bin_first_minimum]
                ),
            }
        )
        for r, count, g, cn in zip(r_mid, counts, g_r, coordination_cumulative):
            rdf_rows.append(
                {
                    "frame": frame,
                    "timestep": timestep,
                    "strain": strain,
                    "r": float(r),
                    "count": int(count),
                    "g_r": float(g),
                    "coordination_cumulative": float(cn),
                }
            )

    rdf_path, coord_path = write_outputs(outdir, rdf_rows, coord_rows)
    if not args.no_plots:
        make_plots(outdir, rdf_rows, coord_rows, selected_strains, args.rmax)

    print(f"Read {len(paths)} CD-center files")
    print(f"Wrote {rdf_path}")
    print(f"Wrote {coord_path}")
    print(f"Wrote plots to {outdir}/")
    print(f"CD-CD first-minimum cutoff r_cut = {coord_cut_first_minimum:.3f} A")
    print(f"CD-CD first-peak cutoff r_cut = {coord_cut_first_peak:.3f} A")
    print(
        "CD-CD coordination to first minimum: "
        f"{coord_rows[0]['coordination_first_minimum']:.3f} -> "
        f"{coord_rows[-1]['coordination_first_minimum']:.3f}"
    )
    print(
        "CD-CD coordination to first peak: "
        f"{coord_rows[0]['coordination_first_peak']:.3f} -> "
        f"{coord_rows[-1]['coordination_first_peak']:.3f}"
    )


if __name__ == "__main__":
    main()
