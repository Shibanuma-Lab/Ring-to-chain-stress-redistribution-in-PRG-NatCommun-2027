#!/usr/bin/env python3

"""
Extract unwrapped PEG main-chain coordinates from a LAMMPS lammpstrj file.

This is the extraction step separated from analyze_chain_stretch_from_lammpstrj.py.
It reads the large trajectory once, keeps PEG molecules, trims PEG end caps,
filters selected main-chain atom types, unwraps coordinates, and writes one
compact coordinate data file per processed frame.

Output file format:
  # Frame: <frame_index>
  # Timestep: <timestep>
  # Box dimensions: xlo=... xhi=... ylo=... yhi=... zlo=... zhi=...
  # Columns: chain_id atom_id atom_type x y z
  1 123 5 1.0 2.0 3.0
  ...

Example:
  python3 extract_peg_chain_coords_from_lammpstrj.py tensile-50chains_interaction_wise.lammpstrj
"""

import argparse
import os
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait


def parse_atom_types(value):
    if not value.strip():
        return set()
    return {int(item) for item in value.split(",") if item.strip()}


def is_peg_molecule(mol_id, molecules_per_chain):
    return (mol_id - 1) % molecules_per_chain == 0


def output_chain_id(mol_id, molecules_per_chain, keep_original):
    if keep_original:
        return mol_id
    return (mol_id - 1) // molecules_per_chain + 1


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
    lengths = {"x": xhi - xlo, "y": yhi - ylo, "z": zhi - zlo}
    box_line = (
        f"# Box dimensions: xlo={xlo} xhi={xhi} "
        f"ylo={ylo} yhi={yhi} zlo={zlo} zhi={zhi}"
    )
    return lengths, box_line


def get_column_indices(atom_header):
    columns = atom_header.split()[2:]
    required = ["id", "mol", "type", "x", "y", "z"]
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(
            f"ITEM: ATOMS header is missing required column(s): {', '.join(missing)}"
        )

    indices = {name: columns.index(name) for name in required}
    if all(name in columns for name in ("ix", "iy", "iz")):
        indices["ix"] = columns.index("ix")
        indices["iy"] = columns.index("iy")
        indices["iz"] = columns.index("iz")
    return indices


def should_process_frame(frame_index, timestep, args):
    if args.frame_index is not None and frame_index != args.frame_index:
        return False
    if args.timestep is not None and timestep != args.timestep:
        return False
    return True


def trim_and_filter_chain_atoms(atom_records, trim_start, trim_end, target_atom_types):
    atom_records.sort(key=lambda item: item["atom_id"])
    if len(atom_records) <= trim_start + trim_end:
        return []

    if trim_end > 0:
        trimmed = atom_records[trim_start:-trim_end]
    else:
        trimmed = atom_records[trim_start:]

    if target_atom_types:
        trimmed = [atom for atom in trimmed if atom["atom_type"] in target_atom_types]
    return trimmed


def unwrap_with_image_flags(atom_records, lengths):
    points = []
    lx = lengths["x"]
    ly = lengths["y"]
    lz = lengths["z"]
    for atom in atom_records:
        points.append(
            {
                "chain_id": atom["chain_id"],
                "atom_id": atom["atom_id"],
                "atom_type": atom["atom_type"],
                "x": atom["x"] + atom["ix"] * lx,
                "y": atom["y"] + atom["iy"] * ly,
                "z": atom["z"] + atom["iz"] * lz,
            }
        )
    return points


def unwrap_by_chain_order(atom_records, lengths):
    if not atom_records:
        return []

    lx = lengths["x"]
    ly = lengths["y"]
    lz = lengths["z"]
    half = {"x": lx / 2.0, "y": ly / 2.0, "z": lz / 2.0}
    box = {"x": lx, "y": ly, "z": lz}

    first = atom_records[0]
    points = [
        {
            "chain_id": first["chain_id"],
            "atom_id": first["atom_id"],
            "atom_type": first["atom_type"],
            "x": first["x"],
            "y": first["y"],
            "z": first["z"],
        }
    ]
    previous_wrapped = {"x": first["x"], "y": first["y"], "z": first["z"]}
    previous_unwrapped = {"x": first["x"], "y": first["y"], "z": first["z"]}

    for atom in atom_records[1:]:
        current = {"x": atom["x"], "y": atom["y"], "z": atom["z"]}
        unwrapped = {}
        for axis in ("x", "y", "z"):
            delta = current[axis] - previous_wrapped[axis]
            if delta > half[axis]:
                delta -= box[axis]
            elif delta < -half[axis]:
                delta += box[axis]
            unwrapped[axis] = previous_unwrapped[axis] + delta

        points.append(
            {
                "chain_id": atom["chain_id"],
                "atom_id": atom["atom_id"],
                "atom_type": atom["atom_type"],
                "x": unwrapped["x"],
                "y": unwrapped["y"],
                "z": unwrapped["z"],
            }
        )
        previous_wrapped = current
        previous_unwrapped = unwrapped
    return points


def unwrap_chain(atom_records, lengths, has_image_flags):
    if has_image_flags:
        return unwrap_with_image_flags(atom_records, lengths)
    return unwrap_by_chain_order(atom_records, lengths)


def output_path_for_frame(output_dir, prefix, frame_index, timestep):
    filename = f"{prefix}_frame-{frame_index:06d}_timestep-{timestep}.data"
    return os.path.join(output_dir, filename)


def process_frame_task(
    frame_index,
    timestep,
    lengths,
    box_line,
    chain_atoms,
    target_atom_types,
    trim_start,
    trim_end,
    has_image_flags,
    output_dir,
    prefix,
):
    all_points = []
    chain_count = 0
    for chain_id, atom_records in sorted(chain_atoms.items()):
        main_chain_atoms = trim_and_filter_chain_atoms(
            atom_records, trim_start, trim_end, target_atom_types
        )
        points = unwrap_chain(main_chain_atoms, lengths, has_image_flags)
        if not points:
            continue
        all_points.extend(points)
        chain_count += 1

    output_path = output_path_for_frame(output_dir, prefix, frame_index, timestep)
    with open(output_path, "w") as f:
        f.write(f"# Frame: {frame_index}\n")
        f.write(f"# Timestep: {timestep}\n")
        f.write(box_line + "\n")
        f.write("# Columns: chain_id atom_id atom_type x y z\n")
        for point in all_points:
            f.write(
                f"{point['chain_id']} {point['atom_id']} {point['atom_type']} "
                f"{point['x']:.10f} {point['y']:.10f} {point['z']:.10f}\n"
            )

    return {
        "frame_index": frame_index,
        "timestep": timestep,
        "chain_count": chain_count,
        "point_count": len(all_points),
        "output_path": output_path,
    }


def report_result(result):
    print(
        f"Wrote {result['point_count']} atoms from {result['chain_count']} chains "
        f"for frame {result['frame_index']} timestep {result['timestep']}: "
        f"{result['output_path']}"
    )


def process_lammpstrj(args):
    target_atom_types = parse_atom_types(args.atom_types)
    os.makedirs(args.output_dir, exist_ok=True)

    futures = set()
    processed = 0
    frame_index = -1

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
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
                    raise ValueError(f"Expected ITEM: BOX BOUNDS at timestep {timestep}")
                box_lines = [traj.readline(), traj.readline(), traj.readline()]
                lengths, box_line = parse_box_bounds(box_lines)

                atom_header = traj.readline()
                if not atom_header.startswith("ITEM: ATOMS"):
                    raise ValueError(f"Expected ITEM: ATOMS at timestep {timestep}")
                indices = get_column_indices(atom_header)
                has_image_flags = all(key in indices for key in ("ix", "iy", "iz"))

                process_this = should_process_frame(frame_index, timestep, args)
                chain_atoms = defaultdict(list) if process_this else None

                for _ in range(atom_count):
                    atom_line = traj.readline()
                    if not atom_line:
                        raise ValueError(
                            f"Unexpected end of file inside atoms at timestep {timestep}"
                        )
                    if not process_this:
                        continue

                    parts = atom_line.split()
                    mol_id = int(parts[indices["mol"]])
                    if not is_peg_molecule(mol_id, args.molecules_per_chain):
                        continue

                    chain_id = output_chain_id(
                        mol_id, args.molecules_per_chain, args.keep_original_mol_ids
                    )
                    atom_record = {
                        "chain_id": chain_id,
                        "atom_id": int(parts[indices["id"]]),
                        "atom_type": int(parts[indices["type"]]),
                        "x": float(parts[indices["x"]]),
                        "y": float(parts[indices["y"]]),
                        "z": float(parts[indices["z"]]),
                        "ix": 0,
                        "iy": 0,
                        "iz": 0,
                    }
                    if has_image_flags:
                        atom_record["ix"] = int(parts[indices["ix"]])
                        atom_record["iy"] = int(parts[indices["iy"]])
                        atom_record["iz"] = int(parts[indices["iz"]])
                    chain_atoms[chain_id].append(atom_record)

                if not process_this:
                    continue

                futures.add(
                    executor.submit(
                        process_frame_task,
                        frame_index,
                        timestep,
                        lengths,
                        box_line,
                        dict(chain_atoms),
                        target_atom_types,
                        args.trim_start,
                        args.trim_end,
                        has_image_flags,
                        args.output_dir,
                        args.output_prefix,
                    )
                )

                if len(futures) >= max(1, args.workers * 2):
                    done, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        report_result(future.result())
                        processed += 1

                if args.max_frames is not None and processed + len(futures) >= args.max_frames:
                    break
                if args.frame_index is not None or args.timestep is not None:
                    break

        for future in futures:
            report_result(future.result())
            processed += 1

    if processed == 0:
        raise ValueError("No frames matched the requested selection.")
    print(f"Finished extracting {processed} frames.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extract unwrapped PEG main-chain coordinate data files."
    )
    parser.add_argument("input_lammpstrj", help="Input LAMMPS dump trajectory file")
    parser.add_argument(
        "--output-dir",
        default="peg_chain_coords_from_lammpstrj",
        help="Output directory for compact chain coordinate data files.",
    )
    parser.add_argument("--output-prefix", default="peg_chains")
    parser.add_argument("--molecules-per-chain", type=int, default=107)
    parser.add_argument("--atom-types", default="5,73")
    parser.add_argument("--trim-start", type=int, default=35)
    parser.add_argument("--trim-end", type=int, default=29)
    parser.add_argument("--frame-index", type=int, default=None)
    parser.add_argument("--timestep", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--keep-original-mol-ids", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.molecules_per_chain <= 1:
        parser.error("--molecules-per-chain must be > 1")
    if args.trim_start < 0:
        parser.error("--trim-start must be >= 0")
    if args.trim_end < 0:
        parser.error("--trim-end must be >= 0")
    if args.frame_index is not None and args.frame_index < 0:
        parser.error("--frame-index must be >= 0")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be > 0")
    if args.workers <= 0:
        parser.error("--workers must be > 0")
    process_lammpstrj(args)


if __name__ == "__main__":
    main()
