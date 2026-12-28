#!/usr/bin/env python3

"""
Visualize one extracted PRG trajectory frame with PyVista.

The script combines:
  - PEG main-chain coordinates from peg_chain_coords_from_lammpstrj
  - CD centers from cd_centers_from_lammpstrj
  - CD normal vectors from cd_normal_vectors_from_lammpstrj

Examples:
  # Enhanced rendering of the first frame (PBR + contact occlusion + depth).
  python3 visualize_extracted_model.py --frame-index 0

  # Correctly ordered translucent CDs; uses a separate transparency pipeline.
  python3 visualize_extracted_model.py --frame-index 0 --cd-opacity 0.6

  # Previous rendering style for a controlled comparison.
  python3 visualize_extracted_model.py --frame-index 0 --render-style legacy

  python3 visualize_extracted_model.py --frame-index 200

  python3 visualize_extracted_model.py \
      --timestep 100000 \
      --pbc-mode wrapped \
      --view z \
      --output model_timestep-100000.png

  python3 visualize_extracted_model.py \
      --frame-index 200 \
      --interactive
"""

import argparse
import itertools
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pyvista as pv


FRAME_PATTERN = re.compile(r"frame-(\d+)_timestep-(-?\d+)")
REFERENCE_CAMERA_SCALE = 288.681775
BOX_PATTERN = re.compile(
    r"xlo=([-+0-9.eE]+)\s+xhi=([-+0-9.eE]+)\s+"
    r"ylo=([-+0-9.eE]+)\s+yhi=([-+0-9.eE]+)\s+"
    r"zlo=([-+0-9.eE]+)\s+zhi=([-+0-9.eE]+)"
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Visualize PEG chains and oriented CD rings for one extracted "
            "lammpstrj frame."
        )
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--frame-index", type=int, help="Zero-based extracted frame index"
    )
    selection.add_argument("--timestep", type=int, help="LAMMPS timestep")

    parser.add_argument(
        "--render-style", choices=("enhanced", "legacy"), default="enhanced",
        help="enhanced: PBR, studio lights, SSAO and depth cueing (default); "
             "legacy: reproduce the previous renderer for comparison",
    )

    base_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--chain-dir",
        type=Path,
        default=base_dir / "peg_chain_coords_from_lammpstrj",
    )
    parser.add_argument(
        "--center-dir",
        type=Path,
        default=base_dir / "cd_centers_from_lammpstrj",
    )
    parser.add_argument(
        "--normal-dir",
        type=Path,
        default=base_dir / "cd_normal_vectors_from_lammpstrj",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="PNG output path; default: model_visualization/<frame>.png",
    )
    parser.add_argument(
        "--pbc-mode",
        choices=("wrapped", "continuous"),
        default="wrapped",
        help=(
            "wrapped: show the primary periodic box and split chains at box "
            "boundaries; continuous: preserve unwrapped chains and move each "
            "CD to the nearest periodic image"
        ),
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open an interactive PyVista window and also save the screenshot",
    )
    parser.add_argument(
        "--view",
        choices=("iso", "x", "y", "z"),
        default="z",
        help="Initial camera direction",
    )
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--height", type=int, default=2160)
    parser.add_argument("--background", default="white")
    parser.add_argument("--chain-color", default="#5b63f3")
    parser.add_argument("--cd-color", default="#f2d236")
    parser.add_argument("--end-color", default="#bb2638")
    parser.add_argument("--chain-radius", type=float, default=1.0)
    parser.add_argument("--chain-sides", type=int, default=40)
    parser.add_argument(
        "--cd-opacity", type=float, default=None,
        help="CD opacity; enhanced defaults to 1 for reliable contact occlusion, "
             "legacy defaults to 0.6",
    )
    parser.add_argument("--cd-height", type=float, default=13.0)
    parser.add_argument("--cd-bottom-radius", type=float, default=7.75)
    parser.add_argument("--cd-top-radius", type=float, default=6.0)
    parser.add_argument("--cd-inner-radius", type=float, default=4.0)
    parser.add_argument("--cd-sides", type=int, default=90)
    parser.add_argument(
        "--cd-render-mode",
        choices=("merged", "chain", "depth", "individual"),
        default=None,
        help=(
            "merged: fastest single transparent actor; chain: one actor per "
            "PEG chain; depth: camera-depth-sorted transparent batches "
            "; individual: one actor per CD for small selections only. "
            "Default: merged for opaque CDs, depth for translucent CDs."
        ),
    )
    parser.add_argument(
        "--cd-batch-size",
        type=int,
        default=48,
        help="Number of depth-adjacent CDs per transparent actor (default: 48)",
    )
    parser.add_argument(
        "--cd-sharp-edges",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Split surface normals at CD rims (default: enabled in enhanced, "
            "disabled in legacy). Preserves the flat annular end faces."
        ),
    )
    parser.add_argument(
        "--cd-edge-lines",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Draw polygon edges on CDs; mainly useful for diagnostic views",
    )
    parser.add_argument("--cd-edge-color", default="#b59816")
    parser.add_argument("--cd-edge-opacity", type=float, default=0.22)
    parser.add_argument("--cd-edge-width", type=float, default=0.4)
    parser.add_argument(
        "--cd-rim-lines",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Draw the four physical rim rings of every CD so overlapping CDs "
            "remain individually distinguishable"
        ),
    )
    parser.add_argument("--cd-rim-color", default="#9f8610")
    parser.add_argument("--cd-rim-opacity", type=float, default=0.48)
    parser.add_argument("--cd-rim-width", type=float, default=0.8)
    parser.add_argument("--end-radius", type=float, default=3.5)
    parser.add_argument(
        "--show-chain-ends",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--show-box", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--show-axes", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--show-chains", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--show-cds", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--cds-per-chain",
        type=int,
        help="Override automatic CD-to-chain mapping",
    )
    parser.add_argument(
        "--max-chains",
        type=int,
        help="Visualize only the first N chains and their CDs",
    )
    parser.add_argument(
        "--parallel-projection",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--camera-scale",
        type=float,
        default=REFERENCE_CAMERA_SCALE,
        help=(
            "Fixed parallel camera scale shared by all frames. The default "
            f"({REFERENCE_CAMERA_SCALE:.6f}) is calibrated from timestep "
            "200000 at 3840x2160 with about 4 percent total horizontal margin."
        ),
    )
    parser.add_argument(
        "--auto-camera-fit",
        action="store_true",
        help=(
            "Fit each frame independently. This changes the physical display "
            "scale between frames and overrides --camera-scale."
        ),
    )
    parser.add_argument(
        "--camera-padding",
        type=float,
        default=0.04,
        help=(
            "Fractional margin around the projected model when camera scale "
            "is fitted automatically (default: 0.04)"
        ),
    )
    parser.add_argument(
        "--depth-peeling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Order-independent transparency; defaults on for translucent CDs "
            "in enhanced mode. Use --no-depth-peeling if unsupported."
        ),
    )
    parser.add_argument(
        "--ssao", action=argparse.BooleanOptionalAction, default=None,
        help="Contact occlusion on opaque surfaces (default: enhanced only)",
    )
    parser.add_argument("--ssao-radius", type=float, default=6.0,
                        help="Occlusion distance in model units (default: 6)")
    parser.add_argument(
        "--ssao-bias", type=float, default=0.6,
        help="Depth tolerance in model units; 0.6 suppresses self-occlusion "
             "bands from VTK's half-float position buffer at this scene scale",
    )
    parser.add_argument("--ssao-samples", type=int, default=128)
    parser.add_argument("--chain-roughness", type=float, default=0.38)
    parser.add_argument("--cd-roughness", type=float, default=0.48)
    parser.add_argument("--light-intensity", type=float, default=3.0,
                        help="Multiplier for the enhanced studio light rig")
    parser.add_argument(
        "--depth-cue", choices=("darken", "fade", "none"), default=None,
        help="Camera-space depth shading: darken distant geometry (enhanced "
             "default), fade it toward the background, or none",
    )
    parser.add_argument("--depth-strength", type=float, default=0.6,
                        help="Maximum depth shading fraction, in [0, 1]")
    parser.add_argument(
        "--depth-span", type=float,
        help="Distance over which depth shading reaches full strength; default "
             "is the reference box projected along the viewing direction",
    )
    parser.add_argument(
        "--depth-reference-bounds", type=float, nargs=6,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Optional fixed bounds for depth shading across multiple frames; "
             "default is this frame's simulation box",
    )
    parser.add_argument(
        "--anti-aliasing",
        choices=("none", "ssaa", "msaa", "fxaa"),
        default="ssaa",
        help="Screen-space anti-aliasing mode (default: ssaa)",
    )
    args = parser.parse_args(argv)

    enhanced = args.render_style == "enhanced"
    if args.cd_opacity is None:
        args.cd_opacity = 1.0 if enhanced else 0.6
    if args.cd_render_mode is None:
        args.cd_render_mode = "merged" if enhanced and args.cd_opacity == 1 else "depth"
    if args.cd_sharp_edges is None:
        args.cd_sharp_edges = enhanced
    if args.ssao is None:
        args.ssao = enhanced
    if args.depth_cue is None:
        args.depth_cue = "darken" if enhanced else "none"
    if args.depth_peeling is None:
        args.depth_peeling = enhanced and args.cd_opacity < 1

    if args.frame_index is not None and args.frame_index < 0:
        parser.error("--frame-index must be non-negative")
    for name in ("width", "height", "chain_sides", "cd_sides"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if min(args.cd_sides, args.chain_sides) < 3:
        parser.error("--cd-sides and --chain-sides must be at least 3")
    if args.max_chains is not None and args.max_chains <= 0:
        parser.error("--max-chains must be positive")
    if args.camera_scale is not None and args.camera_scale <= 0:
        parser.error("--camera-scale must be positive")
    if args.camera_padding < 0:
        parser.error("--camera-padding must be non-negative")
    if not 0.0 <= args.cd_edge_opacity <= 1.0:
        parser.error("--cd-edge-opacity must be between 0 and 1")
    if args.cd_edge_width <= 0:
        parser.error("--cd-edge-width must be positive")
    if args.cd_batch_size <= 0:
        parser.error("--cd-batch-size must be positive")
    if not 0.0 <= args.cd_rim_opacity <= 1.0:
        parser.error("--cd-rim-opacity must be between 0 and 1")
    if args.cd_rim_width <= 0:
        parser.error("--cd-rim-width must be positive")
    for name in ("cd_opacity", "chain_roughness", "cd_roughness", "depth_strength"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    for name in ("ssao_radius", "light_intensity", "chain_radius", "end_radius",
                 "cd_height", "cd_inner_radius", "cd_top_radius", "cd_bottom_radius"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.cd_inner_radius >= min(args.cd_top_radius, args.cd_bottom_radius):
        parser.error("--cd-inner-radius must be smaller than both outer radii")
    if not np.isfinite(args.ssao_bias) or args.ssao_bias < 0 or not 1 <= args.ssao_samples <= 256:
        parser.error("SSAO requires non-negative bias and 1..256 samples")
    if args.depth_span is not None and (not np.isfinite(args.depth_span) or args.depth_span <= 0):
        parser.error("--depth-span must be finite and positive")
    if args.depth_reference_bounds is not None:
        bounds = np.asarray(args.depth_reference_bounds).reshape(3, 2)
        if not np.all(np.isfinite(bounds)) or np.any(bounds[:, 1] <= bounds[:, 0]):
            parser.error("--depth-reference-bounds must contain three finite min/max pairs")
    return args


def frame_metadata(path):
    match = FRAME_PATTERN.search(path.name)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def find_frame_file(directory, frame_index, timestep, label):
    directory = directory.resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"{label} directory does not exist: {directory}")

    matches = []
    for path in directory.glob("*.data"):
        metadata = frame_metadata(path)
        if metadata is None:
            continue
        file_frame, file_timestep = metadata
        if frame_index is not None and file_frame != frame_index:
            continue
        if timestep is not None and file_timestep != timestep:
            continue
        matches.append((path, metadata))

    if not matches:
        selector = (
            f"frame {frame_index}"
            if frame_index is not None
            else f"timestep {timestep}"
        )
        raise FileNotFoundError(
            f"No {label} file matching {selector} in {directory}"
        )
    if len(matches) > 1:
        names = ", ".join(path.name for path, _ in matches)
        raise ValueError(f"Multiple {label} files match the selection: {names}")
    return matches[0]


def parse_box_line(line, path):
    match = BOX_PATTERN.search(line)
    if match is None:
        raise ValueError(f"Invalid or missing box dimensions in {path}")
    values = np.asarray([float(value) for value in match.groups()])
    lower = values[[0, 2, 4]]
    upper = values[[1, 3, 5]]
    if np.any(upper <= lower):
        raise ValueError(f"Invalid box bounds in {path}: {values}")
    return lower, upper


def load_chains(path):
    chains = {}
    box = None
    with path.open() as handle:
        for line in handle:
            if line.startswith("#"):
                if "Box dimensions:" in line:
                    box = parse_box_line(line, path)
                continue
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 6:
                raise ValueError(f"Invalid chain record in {path}: {line.rstrip()}")
            chain_id = int(parts[0])
            atom_id = int(parts[1])
            point = np.asarray(parts[3:6], dtype=float)
            chains.setdefault(chain_id, []).append((atom_id, point))

    if box is None:
        raise ValueError(f"No box dimensions found in {path}")
    result = {}
    for chain_id, records in chains.items():
        records.sort(key=lambda record: record[0])
        result[chain_id] = np.asarray([record[1] for record in records])
    if not result:
        raise ValueError(f"No PEG chain coordinates found in {path}")
    return result, box


def load_cd_values(path, value_name):
    values = {}
    box = None
    with path.open() as handle:
        for line in handle:
            if line.startswith("#"):
                if "Box dimensions:" in line:
                    box = parse_box_line(line, path)
                continue
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 4:
                raise ValueError(
                    f"Invalid {value_name} record in {path}: {line.rstrip()}"
                )
            values[int(parts[0])] = np.asarray(parts[1:4], dtype=float)
    if not values:
        raise ValueError(f"No {value_name} values found in {path}")
    return values, box


def validate_boxes(reference, candidates):
    ref_lower, ref_upper = reference
    for label, box in candidates:
        if box is None:
            continue
        lower, upper = box
        if not (
            np.allclose(ref_lower, lower, atol=1.0e-6)
            and np.allclose(ref_upper, upper, atol=1.0e-6)
        ):
            raise ValueError(f"{label} box dimensions do not match chain data")


def wrap_points(points, lower, lengths):
    return lower + np.mod(points - lower, lengths)


def split_wrapped_chain(points, lengths):
    if len(points) < 2:
        return [points]
    jumps = np.abs(np.diff(points, axis=0))
    split_indices = np.flatnonzero(np.any(jumps > lengths / 2.0, axis=1)) + 1
    return [
        segment
        for segment in np.split(points, split_indices)
        if len(segment) >= 2
    ]


def nearest_periodic_image(center, chain_points, lengths):
    delta = chain_points - center
    shifts = np.rint(delta / lengths)
    residual = delta - shifts * lengths
    nearest_index = int(np.argmin(np.einsum("ij,ij->i", residual, residual)))
    return center + shifts[nearest_index] * lengths


def prepare_geometry(chains, centers, normals, box, args):
    lower, upper = box
    lengths = upper - lower
    chain_ids = sorted(chains)
    if args.max_chains is not None:
        chain_ids = chain_ids[: args.max_chains]
    selected_chains = {chain_id: chains[chain_id] for chain_id in chain_ids}

    if set(centers) != set(normals):
        missing_normals = sorted(set(centers) - set(normals))
        missing_centers = sorted(set(normals) - set(centers))
        raise ValueError(
            "CD center/normal IDs differ: "
            f"missing normals={missing_normals[:5]}, "
            f"missing centers={missing_centers[:5]}"
        )

    cds_per_chain = args.cds_per_chain
    if cds_per_chain is None:
        if len(centers) % len(chains) != 0:
            raise ValueError(
                f"Cannot infer CDs per chain from {len(centers)} CDs and "
                f"{len(chains)} chains; use --cds-per-chain"
            )
        cds_per_chain = len(centers) // len(chains)

    selected_centers = {}
    selected_normals = {}
    for cd_id in sorted(centers):
        chain_id = (cd_id - 1) // cds_per_chain + 1
        if chain_id not in selected_chains:
            continue
        center = centers[cd_id]
        if args.pbc_mode == "wrapped":
            center = wrap_points(center[np.newaxis, :], lower, lengths)[0]
        else:
            center = nearest_periodic_image(
                center, selected_chains[chain_id], lengths
            )
        selected_centers[cd_id] = center
        selected_normals[cd_id] = normals[cd_id]

    prepared_chains = {}
    for chain_id, points in selected_chains.items():
        if args.pbc_mode == "wrapped":
            wrapped = wrap_points(points, lower, lengths)
            prepared_chains[chain_id] = split_wrapped_chain(wrapped, lengths)
        else:
            prepared_chains[chain_id] = [points]

    return prepared_chains, selected_centers, selected_normals, cds_per_chain


def create_legacy_tube(points, radius, sides):
    """Build the chain tube with the same cross-section logic as the old plotter."""
    points = np.asarray(points, dtype=float)
    theta = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    circle_x = np.cos(theta)
    circle_y = np.sin(theta)
    vertices = []

    for index, point in enumerate(points):
        if index == 0:
            direction = points[1] - point
        elif index == len(points) - 1:
            direction = point - points[index - 1]
        else:
            direction = points[index + 1] - points[index - 1]

        norm = float(np.linalg.norm(direction))
        if norm == 0.0:
            direction = np.array([0.0, 0.0, 1.0])
        else:
            direction = direction / norm

        reference = (
            np.array([0.0, 1.0, 0.0])
            if np.allclose(np.abs(direction), [0.0, 0.0, 1.0])
            else np.array([0.0, 0.0, 1.0])
        )
        orthogonal_1 = np.cross(direction, reference)
        orthogonal_1 /= np.linalg.norm(orthogonal_1)
        orthogonal_2 = np.cross(direction, orthogonal_1)
        orthogonal_2 /= np.linalg.norm(orthogonal_2)

        section = (
            point
            + radius
            * (
                circle_x[:, np.newaxis] * orthogonal_1
                + circle_y[:, np.newaxis] * orthogonal_2
            )
        )
        vertices.append(section)

    vertices = np.vstack(vertices)
    faces = []
    for segment in range(len(points) - 1):
        base = segment * sides
        next_base = (segment + 1) * sides
        for side in range(sides):
            next_side = (side + 1) % sides
            faces.extend(
                (
                    3,
                    base + side,
                    base + next_side,
                    next_base + side,
                    3,
                    base + next_side,
                    next_base + next_side,
                    next_base + side,
                )
            )
    return pv.PolyData(vertices, np.asarray(faces, dtype=np.int64))


def create_chain_tube(points, radius, sides):
    """Use VTK's continuous tube frame without resampling the chain coordinates.

    Independently choosing a cross-section axis at each bead (the legacy
    implementation) can twist consecutive rings and produce dark zigzags.
    A single polyline lets vtkTubeFilter transport the frame along the chain.
    """
    points = np.asarray(points, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-12]
    points = points[keep]
    if len(points) < 2:
        return pv.PolyData()
    line = pv.PolyData(points)
    line.lines = np.r_[len(points), np.arange(len(points))]
    return line.tube(radius=radius, n_sides=sides, capping=True)


def material_options(args, component):
    if args.render_style == "enhanced":
        return dict(
            pbr=True,
            metallic=0.0,
            roughness=args.cd_roughness if component == "cd" else args.chain_roughness,
            smooth_shading=True,
        )
    return dict(
        smooth_shading=True,
        ambient=0.4 if component == "cd" else 0.2,
        diffuse=0.8,
        specular=0.5 if component == "cd" else 0.1,
        specular_power=20.0 if component == "cd" else 100.0,
        roughness=1.0,
        metallic=0.0 if component == "chain" else 0.1,
    )


def material_color(color, args):
    """Interpret user hex colors as sRGB; VTK's PBR albedo is linear RGB.

    Passing sRGB values directly as linear reflectance washes saturated yellow
    and blue into pastel colors when the PBR shader encodes its output to sRGB.
    Legacy Phong rendering keeps its historical color values.
    """
    if args.render_style == "legacy":
        return color
    rgb = np.asarray(pv.Color(color).float_rgb)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def add_chain_meshes(plotter, chains, args):
    segment_count = 0
    tube_builder = (
        create_chain_tube if args.render_style == "enhanced" else create_legacy_tube
    )
    for chain_id in sorted(chains):
        original_segments = chains[chain_id]
        for points in original_segments:
            if len(points) < 2:
                continue
            tube = tube_builder(
                points,
                radius=args.chain_radius,
                sides=args.chain_sides,
            )
            if tube.n_points == 0:
                continue
            plotter.add_mesh(
                tube,
                color=material_color(args.chain_color, args),
                **material_options(args, "chain"),
            )
            segment_count += 1

        if args.show_chain_ends and original_segments:
            full_points = np.vstack(original_segments)
            for point in (full_points[0], full_points[-1]):
                sphere = pv.Sphere(
                    radius=args.end_radius,
                    center=point,
                    theta_resolution=50,
                    phi_resolution=50,
                )
                plotter.add_mesh(
                    sphere,
                    color=material_color(args.end_color, args),
                    **material_options(args, "end"),
                )
    return segment_count


def perpendicular_bases(normals):
    normals = normals / np.linalg.norm(normals, axis=1)[:, np.newaxis]
    references = np.zeros_like(normals)
    use_y = np.abs(normals[:, 2]) > 0.9
    references[~use_y, 2] = 1.0
    references[use_y, 1] = 1.0
    basis_u = np.cross(references, normals)
    basis_u /= np.linalg.norm(basis_u, axis=1)[:, np.newaxis]
    basis_v = np.cross(normals, basis_u)
    return normals, basis_u, basis_v


def create_cd_mesh(centers, normals, args):
    center_array = np.asarray(centers, dtype=float)
    normal_array = np.asarray(normals, dtype=float)
    norms = np.linalg.norm(normal_array, axis=1)
    valid = norms > 0.0
    if not np.all(valid):
        center_array = center_array[valid]
        normal_array = normal_array[valid]
    normal_array, basis_u, basis_v = perpendicular_bases(normal_array)

    sides = args.cd_sides
    theta = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    radii = np.asarray(
        [
            args.cd_bottom_radius,
            args.cd_top_radius,
            args.cd_inner_radius,
            args.cd_inner_radius,
        ]
    )
    z_values = np.asarray(
        [
            -args.cd_height / 2.0,
            args.cd_height / 2.0,
            args.cd_height / 2.0,
            -args.cd_height / 2.0,
        ]
    )
    local_xy = np.stack(
        [
            radii[:, np.newaxis] * cos_theta,
            radii[:, np.newaxis] * sin_theta,
        ],
        axis=-1,
    ).reshape(-1, 2)
    local_z = np.repeat(z_values, sides)

    points = (
        center_array[:, np.newaxis, :]
        + local_xy[np.newaxis, :, 0, np.newaxis]
        * basis_u[:, np.newaxis, :]
        + local_xy[np.newaxis, :, 1, np.newaxis]
        * basis_v[:, np.newaxis, :]
        + local_z[np.newaxis, :, np.newaxis]
        * normal_array[:, np.newaxis, :]
    ).reshape(-1, 3)

    base_faces = []
    offsets = [0, sides, 2 * sides, 3 * sides]
    for index in range(sides):
        next_index = (index + 1) % sides
        quads = (
            (
                offsets[0] + index,
                offsets[0] + next_index,
                offsets[1] + next_index,
                offsets[1] + index,
            ),
            (
                offsets[1] + index,
                offsets[1] + next_index,
                offsets[2] + next_index,
                offsets[2] + index,
            ),
            (
                offsets[3] + index,
                offsets[2] + index,
                offsets[2] + next_index,
                offsets[3] + next_index,
            ),
            (
                offsets[0] + index,
                offsets[3] + index,
                offsets[3] + next_index,
                offsets[0] + next_index,
            ),
        )
        for quad in quads:
            base_faces.extend(
                (
                    3,
                    quad[0],
                    quad[1],
                    quad[2],
                    3,
                    quad[0],
                    quad[2],
                    quad[3],
                )
            )

    base_faces = np.asarray(base_faces, dtype=np.int64)
    vertices_per_cd = 4 * sides
    face_blocks = np.tile(base_faces, (len(center_array), 1))
    offsets = (
        np.arange(len(center_array), dtype=np.int64) * vertices_per_cd
    )[:, np.newaxis]
    index_mask = np.tile(
        np.asarray([False, True, True, True] * (8 * sides)),
        (len(center_array), 1),
    )
    face_blocks[index_mask] += np.repeat(offsets, 3 * 8 * sides, axis=1).ravel()
    faces = face_blocks.ravel()
    mesh = pv.PolyData(points, faces)
    return mesh, int(np.count_nonzero(~valid))


def create_cd_rim_mesh(points, cd_count, sides):
    lines = []
    vertices_per_cd = 4 * sides
    for cd_index in range(cd_count):
        cd_offset = cd_index * vertices_per_cd
        for ring_index in range(4):
            ring_offset = cd_offset + ring_index * sides
            for side in range(sides):
                lines.extend(
                    (
                        2,
                        ring_offset + side,
                        ring_offset + (side + 1) % sides,
                    )
                )
    rim_mesh = pv.PolyData(np.asarray(points))
    rim_mesh.lines = np.asarray(lines, dtype=np.int64)
    return rim_mesh


def add_cd_meshes(
    plotter,
    cd_ids,
    centers,
    normals,
    cds_per_chain,
    args,
):
    if args.cd_render_mode == "merged":
        groups = [cd_ids]
    elif args.cd_render_mode == "individual":
        groups = [[cd_id] for cd_id in cd_ids]
    elif args.cd_render_mode == "depth":
        camera_directions = {
            "x": np.asarray([1.0, 0.0, 0.0]),
            "y": np.asarray([0.0, -1.0, 0.0]),
            "z": np.asarray([0.0, 0.0, 1.0]),
            "iso": np.asarray([1.0, 1.0, 1.0]) / np.sqrt(3.0),
        }
        camera_direction = camera_directions[args.view]
        sorted_ids = sorted(
            cd_ids,
            key=lambda cd_id: float(
                np.dot(centers[cd_id], camera_direction)
            ),
        )
        groups = [
            sorted_ids[start : start + args.cd_batch_size]
            for start in range(0, len(sorted_ids), args.cd_batch_size)
        ]
    else:
        groups_by_chain = {}
        for cd_id in cd_ids:
            chain_id = (cd_id - 1) // cds_per_chain + 1
            groups_by_chain.setdefault(chain_id, []).append(cd_id)
        groups = [groups_by_chain[key] for key in sorted(groups_by_chain)]

    skipped_normals = 0
    actor_count = 0
    for group in groups:
        cd_mesh, skipped = create_cd_mesh(
            [centers[cd_id] for cd_id in group],
            [normals[cd_id] for cd_id in group],
            args,
        )
        skipped_normals += skipped
        if cd_mesh.n_cells == 0:
            continue

        plotter.add_mesh(
            cd_mesh,
            color=material_color(args.cd_color, args),
            opacity=args.cd_opacity,
            split_sharp_edges=args.cd_sharp_edges,
            show_edges=args.cd_edge_lines,
            edge_color=args.cd_edge_color,
            edge_opacity=args.cd_edge_opacity,
            line_width=args.cd_edge_width,
            **material_options(args, "cd"),
        )
        actor_count += 1
        if args.cd_rim_lines and args.cd_render_mode != "individual":
            rim_mesh = create_cd_rim_mesh(
                cd_mesh.points,
                len(group) - skipped,
                args.cd_sides,
            )
            plotter.add_mesh(
                rim_mesh,
                color=args.cd_rim_color,
                opacity=args.cd_rim_opacity,
                line_width=args.cd_rim_width,
                lighting=False,
                render_lines_as_tubes=False,
            )
    return actor_count, skipped_normals


def set_camera(plotter, view):
    if view == "x":
        plotter.view_yz()
    elif view == "y":
        plotter.view_xz()
    elif view == "z":
        plotter.view_xy()
    else:
        plotter.view_isometric()
    plotter.reset_camera()


def fit_parallel_camera(plotter, view, width, height, padding):
    """Fit projected box corners, including isometric camera orientations."""
    bounds = np.asarray(plotter.bounds, dtype=float)
    corners = np.asarray(list(itertools.product(*bounds.reshape(3, 2))))
    direction = np.asarray(plotter.camera.direction)
    right = np.cross(direction, plotter.camera.up)
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    horizontal_span = np.ptp(corners @ right)
    vertical_span = np.ptp(corners @ up)

    aspect_ratio = width / height
    required_vertical_span = max(
        vertical_span,
        horizontal_span / aspect_ratio,
    )
    plotter.camera.parallel_scale = (
        0.5 * required_vertical_span * (1.0 + padding)
    )


def configure_lighting(plotter, args):
    """Camera-relative key, fill and rim lights; no unshadowed ambient wash."""
    if args.render_style == "legacy":
        return
    plotter.remove_all_lights()
    for position, intensity in (
        ((-0.65, 0.85, 1.0), 1.15),  # upper-left key
        ((0.8, 0.15, 0.5), 0.30),   # gentle fill on the dark side
        ((0.25, 0.65, -1.0), 0.50), # edge separation
        ((0.0, -0.4, 1.0), 0.15),   # prevent completely black undersides
    ):
        plotter.add_light(pv.Light(
            position=position, focal_point=(0, 0, 0),
            light_type="camera light", color="white", positional=False,
            intensity=intensity * args.light_intensity,
        ))


def configure_depth_cue(plotter, actors, reference_bounds, args):
    """Shade by camera-space depth *after* lighting, without changing data.

    Updating just two shader uniforms on camera motion keeps interaction cheap
    even for millions of vertices. Bounds come from the box (or an explicit
    reference), never from the selected chains, so selection does not change
    the depth mapping. This also works for orthographic and perspective views.
    """
    if args.depth_cue == "none" or args.depth_strength == 0:
        return None
    corners = np.asarray(list(itertools.product(*np.asarray(reference_bounds).reshape(3, 2))))
    background = pv.Color(args.background).float_rgb
    uniforms = []
    for actor in actors:
        if not isinstance(actor, pv.Actor) or not actor.prop.lighting:
            continue
        shader = actor.GetShaderProperty()
        custom = shader.GetFragmentCustomUniforms()
        custom.SetUniformf("modelDepthNear", 0.0)
        custom.SetUniformf("modelDepthSpan", 1.0)
        uniforms.append(custom)
        if args.depth_cue == "fade":
            target = "vec3(" + ", ".join(f"{v:.8f}" for v in background) + ")"
        else:
            target = "vec3(0.0)"
        # Preserve VTK's light block, then modify its lit RGB. Leave alpha and
        # the real depth buffer intact for SSAO and order-independent blending.
        shader.AddFragmentShaderReplacement(
            "//VTK::Light::Impl", True,
            "//VTK::Light::Impl\n"
            "  float modelDepthFraction = clamp((-vertexVCVSOutput.z - "
            "modelDepthNear) / modelDepthSpan, 0.0, 1.0);\n"
            f"  gl_FragData[0].rgb = mix(gl_FragData[0].rgb, {target}, "
            f"{args.depth_strength:.8f} * modelDepthFraction);\n",
            False,
        )

    def update_depth(_camera=None, _event=None):
        camera = plotter.camera
        direction = np.asarray(camera.direction, dtype=float)
        distances = (corners - np.asarray(camera.position)) @ direction
        near = float(distances.min())
        span = args.depth_span if args.depth_span is not None else float(np.ptp(distances))
        for custom in uniforms:
            custom.SetUniformf("modelDepthNear", near)
            custom.SetUniformf("modelDepthSpan", max(span, 1e-6))

    update_depth()
    return plotter.camera.AddObserver("ModifiedEvent", update_depth)


def main():
    started = time.perf_counter()
    args = parse_args()
    # Native EGL avoids X-server-specific transparency failures during batch
    # rendering. Honor an explicitly chosen backend and leave interactive X11
    # windows alone. VTK older than 9.4 continues using its available backend.
    if not args.interactive and os.name == "posix":
        os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
    screenshot_scale = 1
    if args.depth_peeling:
        # In VTK 9.4/PyVista 0.45 the post-processing render-pass stack bypasses
        # the renderer's depth-peeling pass. Combining SSAO/SSAA with peeling
        # silently reverts to approximate blending, even on a capable GPU.
        # Use the native peeling pipeline and supersample the screenshot itself.
        if args.ssao:
            print("[INFO] Disabling SSAO for depth peeling; these render passes "
                  "cannot be combined reliably. Opaque mode retains SSAO.")
            args.ssao = False
        if args.anti_aliasing != "none":
            screenshot_scale = 2
            print("[INFO] Depth peeling uses 2x screenshot supersampling "
                  "instead of a post-processing anti-aliasing pass.")
            args.anti_aliasing = "none"
    chain_match = find_frame_file(
        args.chain_dir, args.frame_index, args.timestep, "PEG chain"
    )
    center_match = find_frame_file(
        args.center_dir, args.frame_index, args.timestep, "CD center"
    )
    normal_match = find_frame_file(
        args.normal_dir, args.frame_index, args.timestep, "CD normal-vector"
    )
    selected_metadata = {
        chain_match[1],
        center_match[1],
        normal_match[1],
    }
    if len(selected_metadata) != 1:
        raise ValueError(
            "Selected chain, center, and normal-vector files do not describe "
            "the same frame and timestep"
        )
    frame_index, timestep = selected_metadata.pop()

    print(f"[INFO] frame={frame_index}, timestep={timestep}")
    print(f"[INFO] chains: {chain_match[0]}")
    print(f"[INFO] centers: {center_match[0]}")
    print(f"[INFO] normals: {normal_match[0]}")

    chains, chain_box = load_chains(chain_match[0])
    centers, center_box = load_cd_values(center_match[0], "CD center")
    normals, normal_box = load_cd_values(normal_match[0], "CD normal vector")
    validate_boxes(
        chain_box,
        (("CD center", center_box), ("CD normal-vector", normal_box)),
    )
    prepared = prepare_geometry(
        chains, centers, normals, chain_box, args
    )
    prepared_chains, prepared_centers, prepared_normals, cds_per_chain = prepared

    plotter = pv.Plotter(
        window_size=(args.width, args.height),
        off_screen=not args.interactive,
    )
    plotter.set_background(args.background)
    configure_lighting(plotter, args)
    if args.depth_peeling or args.ssao:
        # Hardware MSAA cannot be combined reliably with these framebuffer
        # passes. SSAA is a separate final pass and remains available.
        plotter.render_window.SetMultiSamples(0)
        if args.anti_aliasing == "msaa":
            print("[INFO] Using SSAA instead of MSAA with SSAO/depth peeling")
            args.anti_aliasing = "ssaa"
    if args.anti_aliasing != "none":
        try:
            plotter.enable_anti_aliasing(args.anti_aliasing)
        except Exception as error:
            print(
                f"[WARNING] {args.anti_aliasing} anti-aliasing could not be "
                f"enabled: {error}"
            )

    segment_count = 0
    if args.show_chains:
        segment_count = add_chain_meshes(plotter, prepared_chains, args)

    skipped_normals = 0
    cd_actor_count = 0
    if args.show_cds:
        cd_ids = sorted(prepared_centers)
        cd_actor_count, skipped_normals = add_cd_meshes(
            plotter,
            cd_ids,
            prepared_centers,
            prepared_normals,
            cds_per_chain,
            args,
        )

    model_actors = tuple(plotter.renderer.actors.values())

    lower, upper = chain_box
    if args.show_box:
        bounds = (
            lower[0],
            upper[0],
            lower[1],
            upper[1],
            lower[2],
            upper[2],
        )
        plotter.add_mesh(
            pv.Box(bounds=bounds),
            color="black",
            style="wireframe",
            line_width=2,
        )
    if args.show_axes:
        plotter.show_axes()
    if args.parallel_projection:
        plotter.enable_parallel_projection()
    if args.ssao:
        plotter.enable_ssao(
            radius=args.ssao_radius, bias=args.ssao_bias,
            kernel_size=args.ssao_samples, blur=True,
        )
        if args.show_cds and args.cd_opacity < 1:
            print("[INFO] SSAO acts on opaque surfaces; translucent CDs have "
                  "weaker contact occlusion. Use --cd-opacity 1 for solid shading.")
    if args.depth_peeling:
        plotter.render_window.SetAlphaBitPlanes(1)
        # Do not rely on PyVista's separate capability probe: support must be
        # checked on the actual window with its active rendering passes.
        plotter.renderer.SetUseDepthPeeling(True)
        plotter.renderer.SetMaximumNumberOfPeels(32)
        plotter.renderer.SetOcclusionRatio(0.0)
    set_camera(plotter, args.view)
    if args.auto_camera_fit and args.parallel_projection:
        fit_parallel_camera(
            plotter,
            args.view,
            args.width,
            args.height,
            args.camera_padding,
        )
    elif args.camera_scale is not None:
        plotter.camera.parallel_scale = args.camera_scale

    depth_bounds = args.depth_reference_bounds
    if depth_bounds is None:
        depth_bounds = np.column_stack(chain_box).ravel().tolist()
    depth_observer = configure_depth_cue(plotter, model_actors, depth_bounds, args)

    if args.output is None:
        output_dir = Path(__file__).resolve().parent / "model_visualization"
        args.output = output_dir / (
            f"model_frame-{frame_index:06d}_timestep-{timestep}_"
            f"{args.pbc_mode}.png"
        )
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[INFO] pbc_mode={args.pbc_mode}, chains={len(prepared_chains)}, "
        f"chain_segments={segment_count}, CDs={len(prepared_centers)}, "
        f"CDs_per_chain={cds_per_chain}, CD_actors={cd_actor_count}, "
        f"CD_render_mode={args.cd_render_mode}, "
        f"CD_rim_lines={args.cd_rim_lines and args.cd_render_mode != 'individual'}, "
        f"skipped_zero_normals={skipped_normals}"
    )
    print(
        f"[INFO] camera_scale={plotter.camera.parallel_scale:.6f}, "
        f"auto_camera_fit={args.auto_camera_fit}, "
        f"anti_aliasing={args.anti_aliasing}"
    )
    print(f"[INFO] style={args.render_style}, PBR={args.render_style == 'enhanced'}, "
          f"SSAO={args.ssao}, depth_cue={args.depth_cue}, "
          f"depth_strength={args.depth_strength}, CD_opacity={args.cd_opacity}")
    # Render once explicitly so the logged backend and depth-peeling status
    # describe the window which actually produced the image.
    plotter.show(auto_close=False, interactive=False)
    peeling_used = bool(plotter.renderer.GetLastRenderingUsedDepthPeeling())
    if args.depth_peeling and args.show_cds and 0 < args.cd_opacity < 1 and not peeling_used:
        print("[WARNING] This render did not use depth peeling; transparency "
              "is approximate on this backend.")
    renderer_info = dict(
        window=plotter.render_window.GetClassName(),
        pyvista=pv.__version__,
        vtk=pv.vtk_version_info,
        depth_peeling_used=peeling_used,
        screenshot_supersampling=screenshot_scale,
    )
    for line in plotter.render_window.ReportCapabilities().splitlines():
        if line.startswith("OpenGL renderer string:"):
            renderer_info["device"] = line.split(":", 1)[1].strip()
    print(f"[INFO] renderer={renderer_info}")
    final_camera = {}

    def save_image(current_plotter):
        final_camera.update(
            position=list(current_plotter.camera.position),
            focal_point=list(current_plotter.camera.focal_point),
            up=list(current_plotter.camera.up),
            parallel_projection=bool(current_plotter.camera.parallel_projection),
            parallel_scale=float(current_plotter.camera.parallel_scale),
            view_angle=float(current_plotter.camera.view_angle),
        )
        if screenshot_scale == 1:
            current_plotter.screenshot(str(args.output))
        else:
            # This is output anti-aliasing, not a change to geometry or shading.
            from PIL import Image
            pixels = current_plotter.screenshot(return_img=True, scale=screenshot_scale)
            Image.fromarray(pixels).resize(
                (args.width, args.height), Image.Resampling.LANCZOS,
            ).save(args.output)

    if args.interactive:
        # Save the final user-selected view before its OpenGL window closes.
        plotter.show(before_close_callback=save_image)
    else:
        save_image(plotter)
        if depth_observer is not None:
            plotter.camera.RemoveObserver(depth_observer)
        plotter.close()
    metadata = dict(
        frame=frame_index, timestep=timestep,
        options={key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()},
        depth_reference_bounds=depth_bounds,
        camera=final_camera,
        geometry=dict(chains=len(prepared_chains), chain_segments=segment_count,
                      cds=len(prepared_centers), skipped_zero_normals=skipped_normals),
        renderer=renderer_info,
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[INFO] image written: {args.output}")


if __name__ == "__main__":
    main()
