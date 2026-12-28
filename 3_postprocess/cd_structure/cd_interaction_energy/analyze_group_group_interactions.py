#!/usr/bin/env python3

"""
Analyze PEG-PEG, PEG-CD, and CD-CD group/group interactions from LAMMPS log.

The input log is expected to contain thermo columns produced by
tensile_100chains_stress_summary_interaction_wise.in:

  v_gg_{total,pair,ksp}_{PEG_PEG,PEG_CD,CD_CD}_E_kcalmol
  v_gg_{total,pair,ksp}_{PEG_PEG,PEG_CD,CD_CD}_Fx/Fy/Fz

Outputs:
  <prefix>_interactions.csv
  <prefix>_summary.csv
  <prefix>_energy_vs_strain.png
  <prefix>_energy_delta_vs_strain.png
  <prefix>_force_magnitude_vs_strain.png
  <prefix>_peg_cd_force_components_vs_strain.png
"""

import argparse
import csv
import math
import os
from pathlib import Path


COMPONENTS = ("PEG_PEG", "PEG_CD", "CD_CD")
PARTS = ("total", "pair", "ksp")
AXES = ("x", "y", "z")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="log.lammps", help="LAMMPS log file.")
    parser.add_argument(
        "--output-prefix",
        default="group_group",
        help="Prefix for output CSV and PNG files.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=20,
        help="Moving-average window in thermo samples for force plots.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Only write CSV files; do not generate PNG figures.",
    )
    return parser.parse_args()


def force_magnitude(row, part, component):
    return math.sqrt(
        sum(row[f"{part}_{component}_F{axis}"] ** 2 for axis in AXES)
    )


def moving_average(values, window):
    if window <= 1:
        return list(values)
    averaged = []
    total = 0.0
    queue = []
    for value in values:
        queue.append(value)
        total += value
        if len(queue) > window:
            total -= queue.pop(0)
        averaged.append(total / len(queue))
    return averaged


def parse_log(path):
    lines = Path(path).read_text(errors="ignore").splitlines()
    header = None
    rows = []

    required_marker = "v_gg_total_PEG_CD_E_kcalmol"
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Step") and required_marker in stripped:
            header = stripped.split()
            continue
        if not header or not stripped:
            continue
        if not (stripped[0].isdigit() or stripped[0] == "-"):
            continue

        parts = stripped.split()
        if len(parts) != len(header):
            continue
        try:
            values = [float(value) for value in parts]
        except ValueError:
            continue

        raw = dict(zip(header, values))
        row = {
            "Step": raw["Step"],
            "Strain": raw["v_strain"],
            "Temp": raw.get("Temp", math.nan),
            "Press": raw.get("Press", math.nan),
            "Pxx": raw.get("Pxx", math.nan),
            "Pyy": raw.get("Pyy", math.nan),
            "Pzz": raw.get("Pzz", math.nan),
        }

        for component in COMPONENTS:
            for part in PARTS:
                energy_key = f"v_gg_{part}_{component}_E_kcalmol"
                row[f"{part}_{component}_E_kcalmol"] = raw[energy_key]
                for axis in AXES:
                    force_key = f"v_gg_{part}_{component}_F{axis}"
                    row[f"{part}_{component}_F{axis}"] = raw[force_key]
                row[f"{part}_{component}_Fmag"] = force_magnitude(row, part, component)
        rows.append(row)

    if not rows:
        raise ValueError(
            f"No group/group thermo rows found in {path}. "
            "Check that the log contains v_gg_* columns."
        )
    return rows


def write_interaction_csv(rows, path):
    base_fields = ["Step", "Strain", "Temp", "Press", "Pxx", "Pyy", "Pzz"]
    fields = list(base_fields)
    for component in COMPONENTS:
        for part in PARTS:
            fields.append(f"{part}_{component}_E_kcalmol")
            fields += [f"{part}_{component}_F{axis}" for axis in AXES]
            fields.append(f"{part}_{component}_Fmag")

    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(rows, path):
    fields = [
        "component",
        "part",
        "initial_E_kcalmol",
        "final_E_kcalmol",
        "delta_E_kcalmol",
        "delta_E_percent_abs_initial",
        "mean_Fmag",
        "max_Fmag",
        "final_Fmag",
    ]

    summary_rows = []
    for component in COMPONENTS:
        for part in PARTS:
            energies = [row[f"{part}_{component}_E_kcalmol"] for row in rows]
            forces = [row[f"{part}_{component}_Fmag"] for row in rows]
            initial = energies[0]
            final = energies[-1]
            delta = final - initial
            percent = delta / abs(initial) * 100.0 if initial else math.nan
            summary_rows.append(
                {
                    "component": component,
                    "part": part,
                    "initial_E_kcalmol": initial,
                    "final_E_kcalmol": final,
                    "delta_E_kcalmol": delta,
                    "delta_E_percent_abs_initial": percent,
                    "mean_Fmag": sum(forces) / len(forces),
                    "max_Fmag": max(forces),
                    "final_Fmag": forces[-1],
                }
            )

    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


def make_plots(rows, prefix, smooth_window):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strain = [row["Strain"] for row in rows]

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for axis, component in zip(axes, COMPONENTS):
        for part in PARTS:
            values = [row[f"{part}_{component}_E_kcalmol"] for row in rows]
            axis.plot(strain, values, lw=1.3, label=part)
        axis.set_ylabel(f"{component.replace('_', '-')} E\n(kcal/mol)")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, ncol=3)
    axes[-1].set_xlabel("Engineering strain")
    fig.tight_layout()
    fig.savefig(f"{prefix}_energy_vs_strain.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for axis, component in zip(axes, COMPONENTS):
        for part in PARTS:
            values = [row[f"{part}_{component}_E_kcalmol"] for row in rows]
            initial = values[0]
            axis.plot(strain, [value - initial for value in values], lw=1.3, label=part)
        axis.axhline(0, color="black", lw=0.8, alpha=0.5)
        axis.set_ylabel(f"{component.replace('_', '-')} delta E\n(kcal/mol)")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, ncol=3)
    axes[-1].set_xlabel("Engineering strain")
    fig.tight_layout()
    fig.savefig(f"{prefix}_energy_delta_vs_strain.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for component in COMPONENTS:
        values = [row[f"total_{component}_Fmag"] for row in rows]
        smoothed = moving_average(values, smooth_window)
        ax.plot(strain, smoothed, lw=1.5, label=component.replace("_", "-"))
    ax.set_yscale("log")
    ax.set_xlabel("Engineering strain")
    ax.set_ylabel("|Total force| (kcal/mol/Angstrom, log)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{prefix}_force_magnitude_vs_strain.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"x": "tab:red", "y": "tab:green", "z": "tab:blue"}
    for axis_name in AXES:
        key = f"total_PEG_CD_F{axis_name}"
        values = [row[key] for row in rows]
        ax.plot(strain, values, lw=0.35, alpha=0.25, color=colors[axis_name])
        ax.plot(
            strain,
            moving_average(values, smooth_window),
            lw=1.4,
            color=colors[axis_name],
            label=f"F{axis_name} smoothed",
        )
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_xlabel("Engineering strain")
    ax.set_ylabel("PEG-CD total force (kcal/mol/Angstrom)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(f"{prefix}_peg_cd_force_components_vs_strain.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    rows = parse_log(args.log)
    prefix = args.output_prefix

    interaction_csv = f"{prefix}_interactions.csv"
    summary_csv = f"{prefix}_summary.csv"
    write_interaction_csv(rows, interaction_csv)
    write_summary_csv(rows, summary_csv)

    if not args.no_plots:
        make_plots(rows, prefix, args.smooth_window)

    print(f"Parsed {len(rows)} thermo rows from {args.log}")
    print(f"Wrote {interaction_csv}")
    print(f"Wrote {summary_csv}")
    if not args.no_plots:
        print(f"Wrote {prefix}_energy_vs_strain.png")
        print(f"Wrote {prefix}_energy_delta_vs_strain.png")
        print(f"Wrote {prefix}_force_magnitude_vs_strain.png")
        print(f"Wrote {prefix}_peg_cd_force_components_vs_strain.png")


if __name__ == "__main__":
    main()
