"""
Extract CD molecule geometric centers from a LAMMPS lammpstrj file.

This is the trajectory-file version of the previous data-file center
extraction workflow. It reads each dump frame, groups CD atoms by molecule id,
applies the same periodic-boundary correction logic used by
3_extract_central_coordinate.py, then writes one center file per processed
frame.

Expected dump columns include at least:
    id mol type x y z

Example:
    python3 extract_cd_centers_from_lammpstrj.py tensile-50chains.lammpstrj

Useful options:
    --timestep 5000
    --frame-index 10
    --output-dir cd_centers_from_traj
    --molecules-per-chain 107
    --workers 8
"""

import argparse
import os
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np


def apply_periodic_boundary_condition(atom_positions, box_size):
    """
    Correct atoms crossing periodic boundaries so each molecule is in one image.

    This keeps the same grouping-and-main-side logic as the original
    data-file script.
    """
    reference_position = atom_positions[0]

    groups = {
        "no_crossing": [],
        "x_crossing": [],
        "y_crossing": [],
        "z_crossing": [],
        "xy_crossing": [],
        "xz_crossing": [],
        "yz_crossing": [],
        "xyz_crossing": [],
    }

    for atom in atom_positions:
        crossing_status = [False, False, False]
        for i in range(3):
            delta = atom[i] - reference_position[i]
            if delta >= box_size[i] / 2 or delta <= -box_size[i] / 2:
                crossing_status[i] = True

        if all(crossing_status):
            groups["xyz_crossing"].append(atom)
        elif crossing_status[0] and crossing_status[1]:
            groups["xy_crossing"].append(atom)
        elif crossing_status[0] and crossing_status[2]:
            groups["xz_crossing"].append(atom)
        elif crossing_status[1] and crossing_status[2]:
            groups["yz_crossing"].append(atom)
        elif crossing_status[0]:
            groups["x_crossing"].append(atom)
        elif crossing_status[1]:
            groups["y_crossing"].append(atom)
        elif crossing_status[2]:
            groups["z_crossing"].append(atom)
        else:
            groups["no_crossing"].append(atom)

    group_sizes = {group: len(atoms) for group, atoms in groups.items()}
    main_side_group = max(group_sizes, key=group_sizes.get)
    main_side_atoms = groups[main_side_group]

    secondary_side_atoms = []
    for group, atoms in groups.items():
        if group != main_side_group:
            secondary_side_atoms.extend(atoms)

    main_side_reference = main_side_atoms[0]

    corrected_secondary_atoms = []
    for atom in secondary_side_atoms:
        corrected_atom = []
        for i in range(3):
            delta = atom[i] - main_side_reference[i]
            if delta >= box_size[i] / 2:
                corrected_atom.append(atom[i] - box_size[i])
            elif delta <= -box_size[i] / 2:
                corrected_atom.append(atom[i] + box_size[i])
            else:
                corrected_atom.append(atom[i])
        corrected_secondary_atoms.append(corrected_atom)

    return np.array(main_side_atoms + corrected_secondary_atoms)


def is_cd_molecule(mol_id, molecules_per_chain):
    return (mol_id - 1) % molecules_per_chain != 0


def output_molecule_id(mol_id, molecules_per_chain, keep_original, all_molecules):
    if keep_original or all_molecules:
        return mol_id

    chain_index = (mol_id - 1) // molecules_per_chain
    molecule_index_in_chain = (mol_id - 1) % molecules_per_chain
    return chain_index * (molecules_per_chain - 1) + molecule_index_in_chain


def parse_box_bounds(lines):
    bounds = []
    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid BOX BOUNDS line: {line.rstrip()}")
        bounds.append((float(parts[0]), float(parts[1])))

    xlo, xhi = bounds[0]
    ylo, yhi = bounds[1]
    zlo, zhi = bounds[2]
    box_size = [xhi - xlo, yhi - ylo, zhi - zlo]
    box_dimensions = (
        f"# Box dimensions: xlo={xlo} xhi={xhi} "
        f"ylo={ylo} yhi={yhi} zlo={zlo} zhi={zhi}"
    )
    return box_size, box_dimensions


def get_required_column_indices(atom_header):
    columns = atom_header.split()[2:]
    required = ["id", "mol", "x", "y", "z"]
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(
            f"ITEM: ATOMS header is missing required column(s): {', '.join(missing)}"
        )

    return {
        "id": columns.index("id"),
        "mol": columns.index("mol"),
        "x": columns.index("x"),
        "y": columns.index("y"),
        "z": columns.index("z"),
    }


def should_process_frame(frame_index, timestep, args):
    if args.frame_index is not None and frame_index != args.frame_index:
        return False
    if args.timestep is not None and timestep != args.timestep:
        return False
    return True


def extract_centers(molecule_data, box_size):
    molecule_centers = {}
    for mol_id, atoms in molecule_data.items():
        atom_data = np.array(atoms)
        corrected_positions = apply_periodic_boundary_condition(atom_data, box_size)
        molecule_centers[mol_id] = (
            float(np.mean(corrected_positions[:, 0])),
            float(np.mean(corrected_positions[:, 1])),
            float(np.mean(corrected_positions[:, 2])),
        )
    return molecule_centers


def write_centers(output_path, timestep, box_dimensions, molecule_centers):
    with open(output_path, "w") as out_file:
        out_file.write(box_dimensions + "\n")
        for mol_id, center in sorted(molecule_centers.items()):
            x_center, y_center, z_center = center
            out_file.write(
                f"{mol_id} {x_center:.6f} {y_center:.6f} {z_center:.6f}\n"
            )


def output_path_for_frame(output_dir, prefix, timestep, frame_index):
    filename = f"{prefix}_frame-{frame_index:06d}_timestep-{timestep}.data"
    return os.path.join(output_dir, filename)


def process_frame_task(
    frame_index,
    timestep,
    box_size,
    box_dimensions,
    molecule_data,
    output_dir,
    prefix,
):
    if not molecule_data:
        raise ValueError(
            f"No molecule coordinates were collected at timestep {timestep}"
        )

    molecule_centers = extract_centers(molecule_data, box_size)
    output_path = output_path_for_frame(output_dir, prefix, timestep, frame_index)
    write_centers(output_path, timestep, box_dimensions, molecule_centers)
    return {
        "frame_index": frame_index,
        "timestep": timestep,
        "center_count": len(molecule_centers),
        "output_path": output_path,
    }


def report_frame_result(result):
    print(
        f"Wrote {result['center_count']} centers for frame "
        f"{result['frame_index']} timestep {result['timestep']}: "
        f"{result['output_path']}"
    )


def collect_completed_futures(pending, block=False):
    if not pending:
        return 0

    if block:
        done, pending_left = wait(pending)
    else:
        done, pending_left = wait(pending, return_when=FIRST_COMPLETED)

    pending.clear()
    pending.update(pending_left)

    completed = 0
    for future in done:
        report_frame_result(future.result())
        completed += 1
    return completed


def process_lammpstrj(args):
    os.makedirs(args.output_dir, exist_ok=True)
    prefix = args.prefix
    if prefix is None:
        prefix = os.path.splitext(os.path.basename(args.input_lammpstrj))[0]
        prefix = f"cd_centers_{prefix}"

    submitted = 0
    completed = 0
    frame_index = -1
    executor = None
    pending = set()
    max_pending_frames = args.max_pending_frames
    if max_pending_frames is None:
        max_pending_frames = max(1, args.workers * 2)

    if args.workers > 1:
        executor = ProcessPoolExecutor(max_workers=args.workers)

    try:
        with open(args.input_lammpstrj, "r") as traj:
            while True:
                line = traj.readline()
                if not line:
                    break
                if line.strip() != "ITEM: TIMESTEP":
                    continue

                frame_index += 1
                timestep_line = traj.readline()
                if not timestep_line:
                    raise ValueError("Unexpected end of file after ITEM: TIMESTEP")
                timestep = int(timestep_line.strip())

                number_header = traj.readline()
                if number_header.strip() != "ITEM: NUMBER OF ATOMS":
                    raise ValueError(
                        f"Expected ITEM: NUMBER OF ATOMS after timestep {timestep}"
                    )
                atom_count = int(traj.readline().strip())

                box_header = traj.readline()
                if not box_header.startswith("ITEM: BOX BOUNDS"):
                    raise ValueError(
                        f"Expected ITEM: BOX BOUNDS at timestep {timestep}"
                    )
                box_lines = [traj.readline(), traj.readline(), traj.readline()]
                box_size, box_dimensions = parse_box_bounds(box_lines)

                atom_header = traj.readline()
                if not atom_header.startswith("ITEM: ATOMS"):
                    raise ValueError(f"Expected ITEM: ATOMS at timestep {timestep}")
                indices = get_required_column_indices(atom_header)

                process_this = should_process_frame(frame_index, timestep, args)
                molecule_data = defaultdict(list) if process_this else None

                for _ in range(atom_count):
                    atom_line = traj.readline()
                    if not atom_line:
                        raise ValueError(
                            "Unexpected end of file inside atoms at timestep "
                            f"{timestep}"
                        )
                    if not process_this:
                        continue

                    parts = atom_line.split()
                    mol_id = int(parts[indices["mol"]])
                    if not args.all_molecules and not is_cd_molecule(
                        mol_id, args.molecules_per_chain
                    ):
                        continue

                    out_mol_id = output_molecule_id(
                        mol_id,
                        args.molecules_per_chain,
                        args.keep_original_mol_ids,
                        args.all_molecules,
                    )
                    x = float(parts[indices["x"]])
                    y = float(parts[indices["y"]])
                    z = float(parts[indices["z"]])
                    molecule_data[out_mol_id].append([x, y, z])

                if not process_this:
                    continue

                if executor is None:
                    result = process_frame_task(
                        frame_index,
                        timestep,
                        box_size,
                        box_dimensions,
                        molecule_data,
                        args.output_dir,
                        prefix,
                    )
                    report_frame_result(result)
                    completed += 1
                else:
                    future = executor.submit(
                        process_frame_task,
                        frame_index,
                        timestep,
                        box_size,
                        box_dimensions,
                        dict(molecule_data),
                        args.output_dir,
                        prefix,
                    )
                    pending.add(future)
                    submitted += 1

                    while len(pending) >= max_pending_frames:
                        completed += collect_completed_futures(pending)

                if executor is None:
                    matched_frames = completed
                else:
                    matched_frames = submitted
                if args.max_frames is not None and matched_frames >= args.max_frames:
                    break
                if args.frame_index is not None or args.timestep is not None:
                    break

        completed += collect_completed_futures(pending, block=True)
    finally:
        if executor is not None:
            executor.shutdown()

    if completed == 0:
        raise ValueError("No frames matched the requested selection.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extract CD molecule centers from a LAMMPS lammpstrj file."
    )
    parser.add_argument("input_lammpstrj", help="Input LAMMPS dump trajectory file")
    parser.add_argument(
        "--output-dir",
        default="cd_centers_from_lammpstrj",
        help="Directory for output center files",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Output file prefix. Default is based on the input filename.",
    )
    parser.add_argument(
        "--molecules-per-chain",
        type=int,
        default=107,
        help="Molecules per PR chain: 1 PEG + CDs. Default: 107",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=None,
        help="Only process this zero-based frame index",
    )
    parser.add_argument(
        "--timestep",
        type=int,
        default=None,
        help="Only process this LAMMPS timestep",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of matched frames to process",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of worker processes for per-frame center calculation. "
            "Default: 1"
        ),
    )
    parser.add_argument(
        "--max-pending-frames",
        type=int,
        default=None,
        help=(
            "Maximum processed frames queued in worker processes. "
            "Default: workers * 2"
        ),
    )
    parser.add_argument(
        "--all-molecules",
        action="store_true",
        help="Compute centers for all molecules instead of filtering PEG molecules out",
    )
    parser.add_argument(
        "--keep-original-mol-ids",
        action="store_true",
        help=(
            "Keep original trajectory molecule ids. By default CD molecules are "
            "renumbered continuously to match the old data-file workflow."
        ),
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.frame_index is not None and args.frame_index < 0:
        parser.error("--frame-index must be >= 0")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be > 0")
    if args.molecules_per_chain <= 1:
        parser.error("--molecules-per-chain must be > 1")
    if args.workers <= 0:
        parser.error("--workers must be > 0")
    if args.max_pending_frames is not None and args.max_pending_frames <= 0:
        parser.error("--max-pending-frames must be > 0")

    process_lammpstrj(args)


if __name__ == "__main__":
    main()
