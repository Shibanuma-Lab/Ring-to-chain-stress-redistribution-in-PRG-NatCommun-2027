#!/usr/bin/env python3

"""
Convert stress information in an interaction-wise LAMMPS lammpstrj file to
engineering stress in MPa.

This script is the lammpstrj-format counterpart of the older
step_1_CD_PEG_data_stress_analyze.py / step_2_CD_PEG_csv_stress_extract.py
workflow.  It streams a large trajectory frame by frame, sums the dumped
per-atom virial terms over PEG and CD atoms, and converts the raw virial sums
to engineering stress.

Expected dump columns include:
  id mol type x y z
  c_atom_stress_total[i]
  c_s_pair[i] c_s_bond[i] c_s_ang[i] c_s_dih[i] c_s_imp[i] c_s_ksp[i] c_s_ke[i]
  c_s_PEG_PEG[i] c_s_PEG_CD[i] c_s_CD_CD[i]

where i = 1, 2, or 3 for x, y, or z tensile direction.

Default output:
  interaction_component_eng_stress_from_lammpstrj.csv

By default, the component-wise PEG/CD stress terms are read from the
lammpstrj file, while the global interaction-wise PEG-PEG / PEG-CD / CD-CD
terms are merged from log.lammps.  This is intentional: the ordinary
stress/atom columns can be summed by atom group, but the per-atom
stress/tally dump columns do not reproduce the global reduce values when
summed from the dump.  The global interaction-wise values should therefore be
taken from the thermo output in log.lammps.

Optional target-timestep output:
  peg_<component>_eng_stress_<timestep>.data
  cd_<component>_eng_stress_<timestep>.data
"""

import argparse
import csv
import os
import sys
from collections import defaultdict


AXIS_TO_INDEX = {"x": 1, "y": 2, "z": 3}
AXIS_TO_LENGTH = {"x": "lx", "y": "ly", "z": "lz"}

COMPONENT_COLUMNS = {
    "total": "c_atom_stress_total[{idx}]",
    "pair": "c_s_pair[{idx}]",
    "bond": "c_s_bond[{idx}]",
    "ang": "c_s_ang[{idx}]",
    "dih": "c_s_dih[{idx}]",
    "imp": "c_s_imp[{idx}]",
    "ksp": "c_s_ksp[{idx}]",
    "ke": "c_s_ke[{idx}]",
}

INTERACTION_COLUMNS = {
    "PEG_PEG_pair": "c_s_PEG_PEG[{idx}]",
    "PEG_CD_pair": "c_s_PEG_CD[{idx}]",
    "CD_CD_pair": "c_s_CD_CD[{idx}]",
}

COMPONENTS = ["total", "pair", "bond", "ang", "dih", "imp", "ksp", "ke"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dump",
        default="tensile-50chains_interaction_wise.lammpstrj",
        help="Input lammpstrj file.",
    )
    parser.add_argument("--axis", choices=["x", "y", "z"], default="x")
    parser.add_argument("--molecules-per-chain", type=int, default=107)
    parser.add_argument("--num-chains", type=int, default=50)
    parser.add_argument(
        "--log",
        default="log.lammps",
        help="LAMMPS log used to merge global interaction-wise MPa values.",
    )
    parser.add_argument(
        "--interaction-source",
        choices=["log", "dump", "none"],
        default="log",
        help=(
            "Source of PEG-PEG/PEG-CD/CD-CD interaction-wise values. "
            "Use 'log' for correct global reduce values."
        ),
    )
    parser.add_argument(
        "--output",
        default="interaction_component_eng_stress_from_lammpstrj.csv",
        help="Output summary CSV in MPa.",
    )
    parser.add_argument(
        "--target-timestep",
        type=int,
        default=None,
        help="Optionally output molecule-wise PEG/CD stress at this timestep.",
    )
    parser.add_argument(
        "--target-component",
        choices=COMPONENTS,
        default="total",
        help="Component used for target-timestep molecule-wise output.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=10,
        help="Print progress every N frames.",
    )
    parser.add_argument(
        "--ss-plot",
        default=None,
        help=(
            "Output stress-strain figure. By default, use the CSV filename "
            "with '_ss.png' appended."
        ),
    )
    parser.add_argument(
        "--no-ss-plot",
        action="store_true",
        help="Do not generate the PEG/CD/PRG stress-strain figure.",
    )
    return parser.parse_args()


def is_peg_molecule(mol_id, molecules_per_chain):
    return (mol_id - 1) % molecules_per_chain == 0


def component_column_names(axis):
    idx = AXIS_TO_INDEX[axis]
    return {key: value.format(idx=idx) for key, value in COMPONENT_COLUMNS.items()}


def interaction_column_names(axis):
    idx = AXIS_TO_INDEX[axis]
    return {key: value.format(idx=idx) for key, value in INTERACTION_COLUMNS.items()}


def box_from_bounds(lines):
    bounds = []
    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid BOX BOUNDS line: {line.rstrip()}")
        bounds.append((float(parts[0]), float(parts[1])))
    xlo, xhi = bounds[0]
    ylo, yhi = bounds[1]
    zlo, zhi = bounds[2]
    return {
        "lx": xhi - xlo,
        "ly": yhi - ylo,
        "lz": zhi - zlo,
        "volume": (xhi - xlo) * (yhi - ylo) * (zhi - zlo),
    }


def engineering_volume(box, initial_box, axis):
    if axis == "x":
        return initial_box["ly"] * initial_box["lz"] * box["lx"]
    if axis == "y":
        return initial_box["lx"] * initial_box["lz"] * box["ly"]
    return initial_box["lx"] * initial_box["ly"] * box["lz"]


def strain_from_box(box, initial_box, axis):
    length_key = AXIS_TO_LENGTH[axis]
    return (box[length_key] - initial_box[length_key]) / initial_box[length_key]


def component_raw_to_eng_mpa(raw_sum, eng_volume):
    """Convert dumped stress/atom raw sums to MPa, matching the old CSV workflow."""
    return (raw_sum / eng_volume) * 0.101325


def tally_raw_to_eng_mpa(raw_sum, eng_volume):
    """Diagnostic conversion for raw stress/tally sums, matching the LAMMPS variable."""
    return -(raw_sum / eng_volume) * 0.101325


def build_header():
    header = ["Frame", "Timestep", "Strain", "lx", "ly", "lz", "Volume", "EngVolume"]

    # Match the manuscript-used summary naming where possible.
    header += [
        "PEG_bonded_eng_stress",
        "CD_bonded_eng_stress",
        "Total_bonded_eng_stress",
        "PEG_bond_eng_stress",
        "CD_bond_eng_stress",
        "Total_bond_eng_stress",
        "PEG_ang_eng_stress",
        "CD_ang_eng_stress",
        "Total_ang_eng_stress",
        "PEG_dih_eng_stress",
        "CD_dih_eng_stress",
        "Total_dih_eng_stress",
        "PEG_imp_eng_stress",
        "CD_imp_eng_stress",
        "Total_imp_eng_stress",
        "PEG_nonbonded_eng_stress",
        "CD_nonbonded_eng_stress",
        "Total_nonbonded_eng_stress",
        "PEG_pair_eng_stress",
        "CD_pair_eng_stress",
        "Total_pair_eng_stress",
        "PEG_ksp_eng_stress",
        "CD_ksp_eng_stress",
        "Total_ksp_eng_stress",
        "PEG_ke_eng_stress",
        "CD_ke_eng_stress",
        "Total_ke_eng_stress",
        "PEG_eng_stress",
        "CD_eng_stress",
        "PRG_eng_stress",
        "PEG_PEG_pair_eng_MPa",
        "PEG_CD_pair_eng_MPa",
        "CD_CD_pair_eng_MPa",
        "pair_interaction_sum_eng_MPa",
    ]
    return header


def zero_component_sums():
    return {
        "PEG": {key: 0.0 for key in COMPONENTS},
        "CD": {key: 0.0 for key in COMPONENTS},
    }


def zero_interaction_sums():
    return {key: 0.0 for key in INTERACTION_COLUMNS}


def require_columns(atom_columns, names):
    missing = [name for name in names if name not in atom_columns]
    if missing:
        raise ValueError(
            "The dump ATOMS header is missing required column(s): "
            + ", ".join(missing)
        )


def parse_interaction_values_from_log(path):
    if not path or not os.path.exists(path):
        return {}

    columns = None
    values_by_step = {}
    needed = [
        "Step",
        "v_PEG_PEG_pair_eng_MPa",
        "v_PEG_CD_pair_eng_MPa",
        "v_CD_CD_pair_eng_MPa",
        "v_pair_interaction_sum_eng_MPa",
    ]
    with open(path, "r", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("Step") and "v_PEG_PEG_pair_eng_MPa" in stripped:
                columns = stripped.split()
                if any(name not in columns for name in needed):
                    columns = None
                continue
            if columns is None:
                continue
            if not stripped or stripped.startswith("WARNING"):
                continue
            parts = stripped.split()
            if len(parts) != len(columns):
                continue
            try:
                row = dict(zip(columns, [float(part) for part in parts]))
            except ValueError:
                continue
            values_by_step[int(row["Step"])] = {
                "PEG_PEG_pair_eng_MPa": row["v_PEG_PEG_pair_eng_MPa"],
                "PEG_CD_pair_eng_MPa": row["v_PEG_CD_pair_eng_MPa"],
                "CD_CD_pair_eng_MPa": row["v_CD_CD_pair_eng_MPa"],
                "pair_interaction_sum_eng_MPa": row["v_pair_interaction_sum_eng_MPa"],
            }
    return values_by_step


def write_target_molecule_outputs(
    target_timestep,
    target_component,
    molecule_sums,
    molecules_per_chain,
    num_chains,
    eng_volume,
    output_dir,
):
    peg_values = []
    cd_values = []
    total_molecules = molecules_per_chain * num_chains
    for mol_id in range(1, total_molecules + 1):
        value = component_raw_to_eng_mpa(molecule_sums.get(mol_id, 0.0), eng_volume)
        if is_peg_molecule(mol_id, molecules_per_chain):
            peg_values.append(value)
        else:
            cd_values.append(value)

    peg_path = os.path.join(
        output_dir, f"peg_{target_component}_eng_stress_{target_timestep}.data"
    )
    cd_path = os.path.join(
        output_dir, f"cd_{target_component}_eng_stress_{target_timestep}.data"
    )

    with open(peg_path, "w") as f:
        for i, value in enumerate(peg_values, start=1):
            f.write(f"{i} {value:.10g}\n")
    with open(cd_path, "w") as f:
        for i, value in enumerate(cd_values, start=1):
            f.write(f"{i} {value:.10g}\n")

    print(f"Wrote target molecule stress: {peg_path}")
    print(f"Wrote target molecule stress: {cd_path}")


def default_ss_plot_path(csv_path):
    stem, _ = os.path.splitext(os.path.abspath(csv_path))
    return f"{stem}_ss.png"


def plot_total_stress_strain(csv_path, output_path):
    strain = []
    peg_stress = []
    cd_stress = []
    prg_stress = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "Strain",
            "PEG_eng_stress",
            "CD_eng_stress",
            "PRG_eng_stress",
        }
        missing = sorted(required.difference(reader.fieldnames or []))
        if missing:
            raise ValueError(
                f"{csv_path} is missing plotting columns: {', '.join(missing)}"
            )
        for row in reader:
            strain.append(float(row["Strain"]))
            peg_stress.append(float(row["PEG_eng_stress"]))
            cd_stress.append(float(row["CD_eng_stress"]))
            prg_stress.append(float(row["PRG_eng_stress"]))

    if not strain:
        raise ValueError(f"No rows were found in {csv_path}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
        }
    )

    figure, axis = plt.subplots(figsize=(6.2, 4.6))
    axis.plot(strain, peg_stress, color="#C0392B", linewidth=2.2, label="PEG chain")
    axis.plot(strain, cd_stress, color="#2874A6", linewidth=2.2, label="CD ring")
    axis.plot(strain, prg_stress, color="#2C3E50", linewidth=2.4, label="PRG total")
    axis.axhline(0.0, color="#626567", linewidth=0.8, linestyle="--")
    axis.set_xlabel("Engineering strain")
    axis.set_ylabel("Engineering stress (MPa)")
    axis.set_title("Component-wise tensile stress")
    axis.grid(True, color="#D5D8DC", linewidth=0.6, alpha=0.7)
    axis.legend()
    figure.tight_layout()

    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote stress-strain figure: {output_path}")


def process_dump(args):
    comp_cols = component_column_names(args.axis)
    inter_cols = interaction_column_names(args.axis)
    required_names = ["id", "mol"] + list(comp_cols.values())
    if args.interaction_source == "dump":
        required_names += list(inter_cols.values())

    log_interactions = {}
    if args.interaction_source == "log":
        log_interactions = parse_interaction_values_from_log(args.log)
        if not log_interactions:
            print(
                f"Warning: no interaction-wise values were read from {args.log}; "
                "interaction columns will be left blank.",
                file=sys.stderr,
            )

    initial_box = None
    target_written = False
    output_dir = os.path.dirname(os.path.abspath(args.output)) or "."

    with open(args.output, "w", newline="") as out_csv:
        writer = csv.DictWriter(out_csv, fieldnames=build_header())
        writer.writeheader()

        with open(args.dump, "r") as dump:
            frame = 0
            while True:
                line = dump.readline()
                if not line:
                    break
                if not line.startswith("ITEM: TIMESTEP"):
                    continue

                timestep_line = dump.readline()
                if not timestep_line:
                    break
                timestep = int(timestep_line.strip())

                number_header = dump.readline()
                if not number_header.startswith("ITEM: NUMBER OF ATOMS"):
                    raise ValueError(f"Expected NUMBER OF ATOMS after timestep {timestep}")
                num_atoms = int(dump.readline().strip())

                box_header = dump.readline()
                if not box_header.startswith("ITEM: BOX BOUNDS"):
                    raise ValueError(f"Expected BOX BOUNDS at timestep {timestep}")
                box = box_from_bounds([dump.readline(), dump.readline(), dump.readline()])
                if initial_box is None:
                    initial_box = box.copy()

                atoms_header = dump.readline().strip()
                if not atoms_header.startswith("ITEM: ATOMS"):
                    raise ValueError(f"Expected ATOMS header at timestep {timestep}")
                atom_columns = atoms_header.split()[2:]
                require_columns(atom_columns, required_names)
                col_index = {name: atom_columns.index(name) for name in atom_columns}

                mol_index = col_index["mol"]
                comp_index = {key: col_index[name] for key, name in comp_cols.items()}
                inter_index = {}
                if args.interaction_source == "dump":
                    inter_index = {key: col_index[name] for key, name in inter_cols.items()}

                component_sums = zero_component_sums()
                interaction_sums = zero_interaction_sums()
                molecule_sums = defaultdict(float) if args.target_timestep == timestep else None

                for _ in range(num_atoms):
                    parts = dump.readline().split()
                    mol_id = int(parts[mol_index])
                    group = "PEG" if is_peg_molecule(mol_id, args.molecules_per_chain) else "CD"

                    for key, idx in comp_index.items():
                        value = float(parts[idx])
                        component_sums[group][key] += value
                        if molecule_sums is not None and key == args.target_component:
                            molecule_sums[mol_id] += value

                    if args.interaction_source == "dump":
                        # Diagnostic mode only.  For the current stress/tally dump
                        # columns, summing these per-atom values does not reproduce
                        # the global reduce values in log.lammps.
                        for key, idx in inter_index.items():
                            interaction_sums[key] += float(parts[idx])

                eng_volume = engineering_volume(box, initial_box, args.axis)
                strain = strain_from_box(box, initial_box, args.axis)

                peg = component_sums["PEG"]
                cd = component_sums["CD"]
                total = {key: peg[key] + cd[key] for key in COMPONENTS}

                bonded = {
                    "PEG": peg["bond"] + peg["ang"] + peg["dih"] + peg["imp"],
                    "CD": cd["bond"] + cd["ang"] + cd["dih"] + cd["imp"],
                }
                bonded["Total"] = bonded["PEG"] + bonded["CD"]
                nonbonded = {
                    "PEG": peg["pair"] + peg["ksp"],
                    "CD": cd["pair"] + cd["ksp"],
                }
                nonbonded["Total"] = nonbonded["PEG"] + nonbonded["CD"]

                if args.interaction_source == "log":
                    interaction_row = log_interactions.get(timestep, {})
                elif args.interaction_source == "dump":
                    interaction_row = {
                        "PEG_PEG_pair_eng_MPa": tally_raw_to_eng_mpa(
                            interaction_sums["PEG_PEG_pair"], eng_volume
                        ),
                        "PEG_CD_pair_eng_MPa": tally_raw_to_eng_mpa(
                            interaction_sums["PEG_CD_pair"], eng_volume
                        ),
                        "CD_CD_pair_eng_MPa": tally_raw_to_eng_mpa(
                            interaction_sums["CD_CD_pair"], eng_volume
                        ),
                    }
                    interaction_row["pair_interaction_sum_eng_MPa"] = (
                        interaction_row["PEG_PEG_pair_eng_MPa"]
                        + interaction_row["PEG_CD_pair_eng_MPa"]
                        + interaction_row["CD_CD_pair_eng_MPa"]
                    )
                else:
                    interaction_row = {}

                row = {
                    "Frame": frame,
                    "Timestep": timestep,
                    "Strain": strain,
                    "lx": box["lx"],
                    "ly": box["ly"],
                    "lz": box["lz"],
                    "Volume": box["volume"],
                    "EngVolume": eng_volume,
                    "PEG_bonded_eng_stress": component_raw_to_eng_mpa(bonded["PEG"], eng_volume),
                    "CD_bonded_eng_stress": component_raw_to_eng_mpa(bonded["CD"], eng_volume),
                    "Total_bonded_eng_stress": component_raw_to_eng_mpa(bonded["Total"], eng_volume),
                    "PEG_bond_eng_stress": component_raw_to_eng_mpa(peg["bond"], eng_volume),
                    "CD_bond_eng_stress": component_raw_to_eng_mpa(cd["bond"], eng_volume),
                    "Total_bond_eng_stress": component_raw_to_eng_mpa(total["bond"], eng_volume),
                    "PEG_ang_eng_stress": component_raw_to_eng_mpa(peg["ang"], eng_volume),
                    "CD_ang_eng_stress": component_raw_to_eng_mpa(cd["ang"], eng_volume),
                    "Total_ang_eng_stress": component_raw_to_eng_mpa(total["ang"], eng_volume),
                    "PEG_dih_eng_stress": component_raw_to_eng_mpa(peg["dih"], eng_volume),
                    "CD_dih_eng_stress": component_raw_to_eng_mpa(cd["dih"], eng_volume),
                    "Total_dih_eng_stress": component_raw_to_eng_mpa(total["dih"], eng_volume),
                    "PEG_imp_eng_stress": component_raw_to_eng_mpa(peg["imp"], eng_volume),
                    "CD_imp_eng_stress": component_raw_to_eng_mpa(cd["imp"], eng_volume),
                    "Total_imp_eng_stress": component_raw_to_eng_mpa(total["imp"], eng_volume),
                    "PEG_nonbonded_eng_stress": component_raw_to_eng_mpa(nonbonded["PEG"], eng_volume),
                    "CD_nonbonded_eng_stress": component_raw_to_eng_mpa(nonbonded["CD"], eng_volume),
                    "Total_nonbonded_eng_stress": component_raw_to_eng_mpa(nonbonded["Total"], eng_volume),
                    "PEG_pair_eng_stress": component_raw_to_eng_mpa(peg["pair"], eng_volume),
                    "CD_pair_eng_stress": component_raw_to_eng_mpa(cd["pair"], eng_volume),
                    "Total_pair_eng_stress": component_raw_to_eng_mpa(total["pair"], eng_volume),
                    "PEG_ksp_eng_stress": component_raw_to_eng_mpa(peg["ksp"], eng_volume),
                    "CD_ksp_eng_stress": component_raw_to_eng_mpa(cd["ksp"], eng_volume),
                    "Total_ksp_eng_stress": component_raw_to_eng_mpa(total["ksp"], eng_volume),
                    "PEG_ke_eng_stress": component_raw_to_eng_mpa(peg["ke"], eng_volume),
                    "CD_ke_eng_stress": component_raw_to_eng_mpa(cd["ke"], eng_volume),
                    "Total_ke_eng_stress": component_raw_to_eng_mpa(total["ke"], eng_volume),
                    "PEG_eng_stress": component_raw_to_eng_mpa(peg["total"], eng_volume),
                    "CD_eng_stress": component_raw_to_eng_mpa(cd["total"], eng_volume),
                    "PRG_eng_stress": component_raw_to_eng_mpa(total["total"], eng_volume),
                    "PEG_PEG_pair_eng_MPa": interaction_row.get("PEG_PEG_pair_eng_MPa", ""),
                    "PEG_CD_pair_eng_MPa": interaction_row.get("PEG_CD_pair_eng_MPa", ""),
                    "CD_CD_pair_eng_MPa": interaction_row.get("CD_CD_pair_eng_MPa", ""),
                    "pair_interaction_sum_eng_MPa": interaction_row.get(
                        "pair_interaction_sum_eng_MPa", ""
                    ),
                }
                writer.writerow(row)

                if molecule_sums is not None and not target_written:
                    write_target_molecule_outputs(
                        timestep,
                        args.target_component,
                        molecule_sums,
                        args.molecules_per_chain,
                        args.num_chains,
                        eng_volume,
                        output_dir,
                    )
                    target_written = True

                frame += 1
                if args.progress_interval > 0 and frame % args.progress_interval == 0:
                    print(
                        f"Processed {frame} frames; timestep={timestep}; "
                        f"strain={strain:.6g}",
                        flush=True,
                    )

    if args.target_timestep is not None and not target_written:
        print(f"Warning: target timestep {args.target_timestep} was not found.", file=sys.stderr)

    print(f"Wrote summary CSV: {args.output}")
    if not args.no_ss_plot:
        plot_path = args.ss_plot or default_ss_plot_path(args.output)
        plot_total_stress_strain(args.output, plot_path)


def main():
    args = parse_args()
    process_dump(args)


if __name__ == "__main__":
    main()
