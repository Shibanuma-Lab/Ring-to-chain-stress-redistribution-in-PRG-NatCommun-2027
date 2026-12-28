#!/usr/bin/env python3

"""
Extract CD ring normal vectors from a LAMMPS lammpstrj trajectory.

The direction definition follows visualization/4_extract_normal_vector.py:
for each CD molecule, sort atoms by atom ID, select the 9th, 47th, and 85th
atoms, correct the three coordinates with the minimum-image convention, and
calculate the unit normal vector from their cross product.

The trajectory is scanned once initially to discover the three target atom IDs
for every CD. During frame processing, only those target coordinates are kept
in memory.

Example:
  python3 extract_cd_normal_vectors_from_lammpstrj.py \
      tensile-100chains_interaction_wise.lammpstrj \
      --workers 4
"""

import argparse
import heapq
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np


TARGET_POSITIONS = (9, 47, 85)
MAX_TARGET_POSITION = max(TARGET_POSITIONS)


def is_cd_molecule(mol_id, molecules_per_chain):
    return (mol_id - 1) % molecules_per_chain != 0


def output_molecule_id(mol_id, molecules_per_chain, keep_original):
    if keep_original:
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
    box_size = np.array([xhi - xlo, yhi - ylo, zhi - zlo], dtype=np.float64)
    box_dimensions = (
        f"# Box dimensions: xlo={xlo} xhi={xhi} "
        f"ylo={ylo} yhi={yhi} zlo={zlo} zhi={zhi}"
    )
    return box_size, box_dimensions


def get_column_indices(atom_header, required):
    columns = atom_header.split()[2:]
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(
            "ITEM: ATOMS header is missing required column(s): "
            + ", ".join(missing)
        )
    return {name: columns.index(name) for name in required}


def read_frame_header(traj):
    while True:
        line = traj.readline()
        if not line:
            return None
        if line.strip() == "ITEM: TIMESTEP":
            break

    timestep_line = traj.readline()
    if not timestep_line:
        raise ValueError("Unexpected end of file after ITEM: TIMESTEP")
    timestep = int(timestep_line.strip())

    number_header = traj.readline()
    if number_header.strip() != "ITEM: NUMBER OF ATOMS":
        raise ValueError(f"Expected ITEM: NUMBER OF ATOMS at timestep {timestep}")
    atom_count = int(traj.readline().strip())

    box_header = traj.readline()
    if not box_header.startswith("ITEM: BOX BOUNDS"):
        raise ValueError(f"Expected ITEM: BOX BOUNDS at timestep {timestep}")
    box_lines = [traj.readline(), traj.readline(), traj.readline()]
    box_size, box_dimensions = parse_box_bounds(box_lines)

    atom_header = traj.readline()
    if not atom_header.startswith("ITEM: ATOMS"):
        raise ValueError(f"Expected ITEM: ATOMS at timestep {timestep}")

    return {
        "timestep": timestep,
        "atom_count": atom_count,
        "box_size": box_size,
        "box_dimensions": box_dimensions,
        "atom_header": atom_header,
    }


def discover_target_atom_ids(input_path, molecules_per_chain, keep_original):
    """
    Discover the selected atom IDs from the first frame.

    A max heap stores only the 85 smallest atom IDs for each CD, so all 262
    atoms per CD do not need to be retained.
    """
    smallest_ids = {}
    atom_counts = {}

    with open(input_path, "r") as traj:
        header = read_frame_header(traj)
        if header is None:
            raise ValueError(f"No trajectory frame found in {input_path}")
        indices = get_column_indices(header["atom_header"], ("id", "mol"))

        for _ in range(header["atom_count"]):
            line = traj.readline()
            if not line:
                raise ValueError(
                    "Unexpected end of file while discovering target atom IDs"
                )
            parts = line.split()
            mol_id = int(parts[indices["mol"]])
            if not is_cd_molecule(mol_id, molecules_per_chain):
                continue

            atom_id = int(parts[indices["id"]])
            atom_counts[mol_id] = atom_counts.get(mol_id, 0) + 1
            heap = smallest_ids.setdefault(mol_id, [])
            if len(heap) < MAX_TARGET_POSITION:
                heapq.heappush(heap, -atom_id)
            elif atom_id < -heap[0]:
                heapq.heapreplace(heap, -atom_id)

    atom_lookup = {}
    cd_count = 0
    for mol_id in sorted(smallest_ids):
        if atom_counts[mol_id] < MAX_TARGET_POSITION:
            raise ValueError(
                f"CD molecule {mol_id} contains only {atom_counts[mol_id]} atoms; "
                f"at least {MAX_TARGET_POSITION} are required"
            )

        atom_ids = sorted(-value for value in smallest_ids[mol_id])
        output_id = output_molecule_id(
            mol_id, molecules_per_chain, keep_original
        )
        for target_index, position in enumerate(TARGET_POSITIONS):
            atom_lookup[atom_ids[position - 1]] = (output_id, target_index)
        cd_count += 1

    if not atom_lookup:
        raise ValueError("No CD target atoms were discovered in the first frame")
    return atom_lookup, cd_count


def apply_minimum_image_to_three_points(points, box_size):
    reference = points[0]
    corrected = points.copy()
    for index in (1, 2):
        delta = corrected[index] - reference
        delta -= box_size * np.rint(delta / box_size)
        corrected[index] = reference + delta
    return corrected


def calculate_normal_vector(points, box_size):
    corrected = apply_minimum_image_to_three_points(points, box_size)
    vector_ab = corrected[1] - corrected[0]
    vector_ac = corrected[2] - corrected[0]
    normal = np.cross(vector_ab, vector_ac)
    norm = float(np.linalg.norm(normal))
    if norm == 0.0:
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)
    return normal / norm


def extract_normal_vectors(target_coordinates, box_size):
    normal_vectors = {}
    degenerate_count = 0
    for cd_id, coordinates in sorted(target_coordinates.items()):
        if any(coordinate is None for coordinate in coordinates):
            missing = [
                str(TARGET_POSITIONS[index])
                for index, coordinate in enumerate(coordinates)
                if coordinate is None
            ]
            raise ValueError(
                f"CD {cd_id} is missing target atom position(s): "
                + ", ".join(missing)
            )

        points = np.asarray(coordinates, dtype=np.float64)
        normal = calculate_normal_vector(points, box_size)
        if not np.any(normal):
            degenerate_count += 1
        normal_vectors[cd_id] = normal
    return normal_vectors, degenerate_count


def output_path_for_frame(output_dir, prefix, frame_index, timestep):
    filename = f"{prefix}_frame-{frame_index:06d}_timestep-{timestep}.data"
    return os.path.join(output_dir, filename)


def write_normal_vectors(
    output_path,
    frame_index,
    timestep,
    box_dimensions,
    normal_vectors,
):
    with open(output_path, "w") as output:
        output.write(f"# Frame: {frame_index}\n")
        output.write(f"# Timestep: {timestep}\n")
        output.write(box_dimensions + "\n")
        output.write(
            "# Direction definition: sorted atom positions 9, 47, and 85\n"
        )
        output.write("# Columns: cd_id nx ny nz\n")
        for cd_id, vector in sorted(normal_vectors.items()):
            output.write(
                f"{cd_id} {vector[0]:.10f} {vector[1]:.10f} "
                f"{vector[2]:.10f}\n"
            )


def process_frame_task(
    frame_index,
    timestep,
    box_size,
    box_dimensions,
    target_coordinates,
    expected_cd_count,
    output_dir,
    prefix,
):
    if len(target_coordinates) != expected_cd_count:
        raise ValueError(
            f"Frame {frame_index} timestep {timestep} contains target atoms "
            f"for {len(target_coordinates)} CDs; expected {expected_cd_count}"
        )

    normal_vectors, degenerate_count = extract_normal_vectors(
        target_coordinates, box_size
    )
    output_path = output_path_for_frame(
        output_dir, prefix, frame_index, timestep
    )
    write_normal_vectors(
        output_path,
        frame_index,
        timestep,
        box_dimensions,
        normal_vectors,
    )
    return {
        "frame_index": frame_index,
        "timestep": timestep,
        "vector_count": len(normal_vectors),
        "degenerate_count": degenerate_count,
        "output_path": output_path,
    }


def report_result(result):
    message = (
        f"Wrote {result['vector_count']} CD normal vectors for frame "
        f"{result['frame_index']} timestep {result['timestep']}: "
        f"{result['output_path']}"
    )
    if result["degenerate_count"]:
        message += (
            f" (zero vectors from degenerate points: "
            f"{result['degenerate_count']})"
        )
    print(message, flush=True)


def collect_completed_futures(pending, block=False):
    if not pending:
        return 0
    if block:
        done, pending_left = wait(pending)
    else:
        done, pending_left = wait(pending, return_when=FIRST_COMPLETED)

    pending.clear()
    pending.update(pending_left)
    for future in done:
        report_result(future.result())
    return len(done)


def should_process_frame(frame_index, timestep, args):
    if args.frame_index is not None and frame_index != args.frame_index:
        return False
    if args.timestep is not None and timestep != args.timestep:
        return False
    return True


def process_lammpstrj(args):
    os.makedirs(args.output_dir, exist_ok=True)
    prefix = args.prefix
    if prefix is None:
        trajectory_name = os.path.splitext(
            os.path.basename(args.input_lammpstrj)
        )[0]
        prefix = f"cd_normal_vectors_{trajectory_name}"

    print("Discovering CD target atom IDs from the first trajectory frame...")
    atom_lookup, expected_cd_count = discover_target_atom_ids(
        args.input_lammpstrj,
        args.molecules_per_chain,
        args.keep_original_mol_ids,
    )
    print(
        f"Discovered {expected_cd_count} CDs and "
        f"{len(atom_lookup)} target atoms."
    )

    executor = None
    pending = set()
    submitted = 0
    completed = 0
    frame_index = -1
    max_pending_frames = args.max_pending_frames
    if max_pending_frames is None:
        max_pending_frames = max(1, args.workers * 2)
    if args.workers > 1:
        executor = ProcessPoolExecutor(max_workers=args.workers)

    try:
        with open(args.input_lammpstrj, "r") as traj:
            while True:
                header = read_frame_header(traj)
                if header is None:
                    break
                frame_index += 1
                timestep = header["timestep"]
                process_this = should_process_frame(
                    frame_index, timestep, args
                )
                indices = get_column_indices(
                    header["atom_header"], ("id", "x", "y", "z")
                )
                target_coordinates = {} if process_this else None

                for _ in range(header["atom_count"]):
                    line = traj.readline()
                    if not line:
                        raise ValueError(
                            f"Unexpected end of file inside timestep {timestep}"
                        )
                    if not process_this:
                        continue

                    parts = line.split()
                    atom_id = int(parts[indices["id"]])
                    target = atom_lookup.get(atom_id)
                    if target is None:
                        continue

                    cd_id, target_index = target
                    coordinates = target_coordinates.setdefault(
                        cd_id, [None, None, None]
                    )
                    coordinates[target_index] = (
                        float(parts[indices["x"]]),
                        float(parts[indices["y"]]),
                        float(parts[indices["z"]]),
                    )

                if not process_this:
                    continue

                task_args = (
                    frame_index,
                    timestep,
                    header["box_size"],
                    header["box_dimensions"],
                    target_coordinates,
                    expected_cd_count,
                    args.output_dir,
                    prefix,
                )
                if executor is None:
                    report_result(process_frame_task(*task_args))
                    completed += 1
                else:
                    pending.add(executor.submit(process_frame_task, *task_args))
                    submitted += 1
                    while len(pending) >= max_pending_frames:
                        completed += collect_completed_futures(pending)

                matched_frames = completed if executor is None else submitted
                if args.max_frames is not None and matched_frames >= args.max_frames:
                    break
                if args.frame_index is not None or args.timestep is not None:
                    break

        completed += collect_completed_futures(pending, block=True)
    finally:
        if executor is not None:
            executor.shutdown()

    if completed == 0:
        raise ValueError("No frames matched the requested selection")
    print(f"Finished extracting CD normal vectors for {completed} frame(s).")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extract CD ring normal vectors from a LAMMPS trajectory."
    )
    parser.add_argument("input_lammpstrj", help="Input lammpstrj trajectory")
    parser.add_argument(
        "--output-dir",
        default="cd_normal_vectors_from_lammpstrj",
        help="Directory for per-frame CD normal-vector files",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Output filename prefix; default is based on the trajectory name",
    )
    parser.add_argument(
        "--molecules-per-chain",
        type=int,
        default=107,
        help="Molecules per PR chain: 1 PEG followed by CDs",
    )
    parser.add_argument(
        "--keep-original-mol-ids",
        action="store_true",
        help="Keep original LAMMPS molecule IDs instead of contiguous CD IDs",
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
        help="Worker processes used for per-frame normal-vector calculation",
    )
    parser.add_argument(
        "--max-pending-frames",
        type=int,
        default=None,
        help="Maximum submitted frames waiting for worker completion",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.molecules_per_chain <= 1:
        parser.error("--molecules-per-chain must be greater than 1")
    if args.frame_index is not None and args.frame_index < 0:
        parser.error("--frame-index must be non-negative")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be greater than zero")
    if args.workers <= 0:
        parser.error("--workers must be greater than zero")
    if args.max_pending_frames is not None and args.max_pending_frames <= 0:
        parser.error("--max-pending-frames must be greater than zero")
    process_lammpstrj(args)


if __name__ == "__main__":
    main()
