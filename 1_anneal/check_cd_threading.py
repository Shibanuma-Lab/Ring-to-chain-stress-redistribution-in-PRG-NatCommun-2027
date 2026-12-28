#!/usr/bin/env python3
"""Check CD aperture crossings by the assigned PEG in a 100-chain LAMMPS data file."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

CHAINS = 100
CDS_PER_CHAIN = 106
MOLECULES_PER_CHAIN = CDS_PER_CHAIN + 1
PEG_SIZE = 5160
CD_SIZE = 262
OXYGEN_RANKS = np.array([9, 28, 47, 66, 85, 104])
BACKBONE_RANKS = (36 + 7 * np.arange(728)[:, None] + np.arange(3)).ravel()
TOL = 1e-7
MERGE_TOL = 1e-6
REGIONS = ("repeat", "low_atom_id_end_cap", "high_atom_id_end_cap")
STATUSES = ("threaded", "multiple_crossings", "on_host_end_cap", "no_host_crossing")


@dataclass
class Model:
    ids: np.ndarray
    xyz: np.ndarray
    low: np.ndarray
    lengths: np.ndarray
    starts: np.ndarray
    edge_starts: np.ndarray
    edges: np.ndarray
    host_edges: list
    topology: dict
    input_peg_bonds: np.ndarray | None = None

    def atoms(self, mol_id):
        return np.arange(self.starts[mol_id - 1], self.starts[mol_id])

    def molecule_edges(self, mol_id):
        return self.edges[self.edge_starts[mol_id - 1]:self.edge_starts[mol_id]]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def content(line):
    return line.split("#", 1)[0].strip()


def records(stream, count):
    return islice((line for line in stream if content(line)), count)


def read_model(path, *, infer_layout=False):
    """The standalone checker uses the original layout. The optimizer can infer copy counts."""
    counts, bounds, masses = {}, {}, {}
    with path.open() as stream:
        in_masses = False
        for line in stream:
            words = content(line).split()
            if not words:
                continue
            if words == ["Atoms"]:
                break
            if words[-3:] == ["xy", "xz", "yz"] or words[-1] in ("avec", "bvec", "cvec", "abc", "origin"):
                raise ValueError("Only orthogonal LAMMPS boxes are supported")
            if len(words) == 2 and words[1] in ("atoms", "bonds"):
                counts[words[1]] = int(words[0])
            if len(words) == 4 and words[2] in ("xlo", "ylo", "zlo"):
                bounds[words[2][0]] = tuple(map(float, words[:2]))
            if words[0] == "Masses":
                in_masses = True
            elif in_masses and words[0].isdigit():
                masses[int(words[0])] = float(words[1])
            else:
                in_masses = False
        else:
            raise ValueError("Missing Atoms section")
        n = counts.get("atoms", 0) if infer_layout else CHAINS * (PEG_SIZE + CDS_PER_CHAIN * CD_SIZE)
        check(n > 0 and counts.get("atoms") == n, f"Expected {n} atoms, found {counts.get('atoms')}")
        check("bonds" in counts, "Missing bond count")
        check(set(bounds) == set("xyz"), "Missing orthogonal box bounds")
        atom_dtype = np.dtype([("id", "i8"), ("mol", "i8"), ("type", "i8"),
                               ("x", "f8"), ("y", "f8"), ("z", "f8")])
        atoms = np.loadtxt(records(stream, n), dtype=atom_dtype, usecols=(0, 1, 2, 4, 5, 6))
        for line in stream:
            if content(line) == "Bonds":
                break
        else:
            raise ValueError("Missing Bonds section")
        raw_bonds = np.loadtxt(records(stream, counts["bonds"]), dtype=np.int64, usecols=(0, 2, 3))

    check(len(atoms) == n and raw_bonds.shape == (counts["bonds"], 3), "Truncated Atoms or Bonds section")
    mol = atoms["mol"]
    chains, cds_per_chain = CHAINS, CDS_PER_CHAIN
    if infer_layout:
        check(mol.min() == 1 and mol.max() <= n, "Expected consecutive positive molecule IDs")
        sizes = np.bincount(mol)[1:]
        chains = int(np.count_nonzero(sizes == PEG_SIZE))
        check(chains > 0 and len(sizes) % chains == 0, "Cannot identify equal-sized PEG/CD units")
        cds_per_chain = len(sizes) // chains - 1
        check(cds_per_chain > 0, "Each PEG must have at least one CD")
    group_size = 1 + cds_per_chain
    total_molecules = chains * group_size
    check(mol.min() == 1 and mol.max() == total_molecules, "Unexpected molecule IDs")
    expected_sizes = np.tile([PEG_SIZE] + [CD_SIZE] * cds_per_chain, chains)
    sizes = np.bincount(mol, minlength=total_molecules + 1)[1:]
    check(np.array_equal(sizes, expected_sizes), "Atoms per molecule do not match the PEG/CD numbering rule")
    atoms = atoms[np.lexsort((atoms["id"], mol))]
    ids = atoms["id"]
    id_order = np.argsort(ids)
    sorted_ids = ids[id_order]
    check(sorted_ids[0] > 0 and np.all(np.diff(sorted_ids) > 0), "Atom IDs must be positive and unique")
    bond_ids = np.sort(raw_bonds[:, 0])
    check(bond_ids[0] > 0 and np.all(np.diff(bond_ids) > 0), "Bond IDs must be positive and unique")
    mapped = np.searchsorted(sorted_ids, raw_bonds[:, 1:])
    check(np.all(mapped < n) and np.array_equal(sorted_ids[mapped], raw_bonds[:, 1:]),
          "A bond refers to a missing atom ID")
    endpoints = id_order[mapped]
    input_peg_bonds = None
    if infer_layout:
        # The historical local-bend gradient accumulates PEG bond terms in file order.
        is_peg = (atoms["mol"][endpoints[:, 0]] - 1) % group_size == 0
        input_peg_bonds = endpoints[is_peg]
    edges = np.sort(endpoints, axis=1)
    del endpoints
    owner = atoms["mol"][edges]
    check(np.all(owner[:, 0] == owner[:, 1]), "Found covalent bonds between different molecule IDs")
    check(np.all(edges[:, 0] != edges[:, 1]), "Found a self-bond")
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    keys = edges[:, 0] * n + edges[:, 1]
    check(np.all(np.diff(keys) > 0), "Found duplicate bonds")

    starts = np.r_[0, np.cumsum(sizes)]
    edge_starts = np.r_[0, np.cumsum(np.bincount(owner[:, 0], minlength=total_molecules + 1)[1:])]
    graph = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
                       shape=(n, n)).tocsr()
    components = connected_components(graph, directed=False, return_labels=False)
    check(components == total_molecules, "A molecule ID contains disconnected atoms")
    del graph
    try:
        atom_mass = np.array([masses[t] for t in np.unique(atoms["type"])])
    except KeyError as exc:
        raise ValueError(f"Missing mass for atom type {exc.args[0]}") from exc
    mass = atom_mass[np.searchsorted(np.unique(atoms["type"]), atoms["type"])]
    check(np.all(np.isfinite(mass) & (mass > 0)), "Missing or invalid Masses values")
    oxygen = np.isclose(mass, 15.999, atol=0.10)
    carbon = np.isclose(mass, 12.011, atol=0.10)
    heavy = mass > 2.2

    cd_molecules = np.flatnonzero(expected_sizes == CD_SIZE)
    rim_atoms = starts[cd_molecules, None] + OXYGEN_RANKS - 1
    check(np.all(oxygen[rim_atoms]), "The six specified CD ranks are not all oxygen")
    degrees = np.bincount(edges.ravel(), minlength=n)
    carbon_neighbors = (np.bincount(edges[:, 0], weights=carbon[edges[:, 1]], minlength=n)
                        + np.bincount(edges[:, 1], weights=carbon[edges[:, 0]], minlength=n))
    check(np.all((degrees[rim_atoms] == 2) & (carbon_neighbors[rim_atoms] == 2)),
          "A specified CD bridge oxygen does not have two carbon neighbors")

    host_edges, cap_sizes = [], []
    for j in range(chains):
        mol_index = j * group_size
        first = starts[mol_index]
        backbone = first + BACKBONE_RANKS - 1
        check(np.all(heavy[backbone]), f"PEG {mol_index+1}: hydrogen in the backbone")
        repeat = np.column_stack([backbone[:-1], backbone[1:]])
        repeat_keys = repeat[:, 0] * n + repeat[:, 1]
        found = np.searchsorted(keys, repeat_keys)
        check(np.all(found < len(keys)) and np.array_equal(keys[found], repeat_keys),
              f"PEG {mol_index+1}: missing adjacent backbone bonds")
        e = edges[edge_starts[mol_index]:edge_starts[mol_index + 1]]
        heavy_edges = e[heavy[e].all(axis=1)]
        low = heavy_edges[heavy_edges[:, 0] < backbone[0]]
        high = heavy_edges[heavy_edges[:, 1] > backbone[-1]]
        join_low = low[low[:, 1] >= backbone[0], 1]
        join_high = high[high[:, 0] <= backbone[-1], 0]
        check(np.array_equal(join_low, backbone[:1]) and np.array_equal(join_high, backbone[-1:]),
              f"PEG {mol_index+1}: end-cap attachment differs from the expected terminal bond")
        check(np.array_equal(heavy_edges[(heavy_edges[:, 0] >= backbone[0]) &
                                        (heavy_edges[:, 1] <= backbone[-1])], repeat),
              f"PEG {mol_index+1}: unexpected heavy-atom bond inside the repeat region")
        host_edges.append((repeat, low, high))
        cap_sizes.append([len(low), len(high)])

    low, high = np.array([bounds[c] for c in "xyz"]).T
    lengths = high - low
    xyz = np.column_stack([atoms[c] for c in "xyz"])
    check(np.all(np.isfinite(lengths) & (lengths > 0)) and np.all(np.isfinite(xyz)), "Invalid box or coordinates")
    topology = {
        "atoms": n, "bonds": len(edges), "covalent_components": components,
        "peg_molecules": chains, "cd_molecules": len(cd_molecules),
        "backbone_atoms_per_peg": len(BACKBONE_RANKS),
        "backbone_bonds_checked": chains * (len(BACKBONE_RANKS) - 1),
        "end_cap_heavy_bonds_by_peg": {str(j * group_size + 1): x
                                       for j, x in enumerate(cap_sizes)},
        "bridge_oxygen_rank_checks": int(rim_atoms.size),
    }
    return Model(ids, wrap_box(xyz - low, lengths), low, lengths, starts, edge_starts, edges, host_edges, topology, input_peg_bonds)


def wrap_box(xyz, lengths):
    wrapped = np.remainder(xyz, lengths)
    return np.where(wrapped >= lengths, 0., wrapped)


def minimum_image(delta, lengths):
    return delta - lengths * np.rint(delta / lengths)


def aperture(model, rim_atoms):
    wrapped = model.xyz[rim_atoms]
    legs = minimum_image(np.roll(wrapped, -1, axis=0) - wrapped, model.lengths)
    check(np.linalg.norm(legs.sum(axis=0)) < MERGE_TOL, "CD oxygen rim does not close under minimum image")
    rim = wrapped[0] + np.vstack([[0., 0., 0.], np.cumsum(legs[:-1], axis=0)])
    center = rim.mean(axis=0)
    offsets = rim - center
    check(np.max(np.linalg.norm(offsets, axis=1)) < model.lengths.min() / 4,
          "CD aperture is too large for an unambiguous local periodic image")
    crosses_boundary = bool(np.any(np.abs(rim - wrapped) > MERGE_TOL))
    return wrap_box(center, model.lengths), offsets, crosses_boundary


class HostBonds:
    def __init__(self, model, regions):
        self.edges = np.concatenate(regions)
        self.region = np.repeat(np.arange(len(regions)), [len(e) for e in regions])
        self.lengths = model.lengths
        self.vectors = minimum_image(model.xyz[self.edges[:, 1]] - model.xyz[self.edges[:, 0]], self.lengths)
        lengths = np.linalg.norm(self.vectors, axis=1)
        check(np.all(lengths > TOL), "A host heavy-atom bond has zero minimum-image length")
        self.half_span = lengths.max() / 2
        self.midpoints = wrap_box(model.xyz[self.edges[:, 0]] + self.vectors / 2, self.lengths)
        self.tree = cKDTree(self.midpoints, boxsize=self.lengths)

    def local(self, center, radius):
        check(radius + self.half_span < self.lengths.min() / 2, "Search radius exceeds local-image limit")
        return np.asarray(sorted(self.tree.query_ball_point(center, radius + self.half_span)), dtype=int)

    def segments(self, center, select):
        mids = minimum_image(self.midpoints[select] - center, self.lengths)
        half = self.vectors[select] / 2
        return np.stack((mids - half, mids + half), axis=1)

    def nearest(self, center):
        first = self.tree.query(center)[1]
        guess = self.segments(center, [first])[0]
        upper = np.linalg.norm(guess.mean(axis=0))
        candidates = sorted(self.tree.query_ball_point(center, upper + self.half_span + TOL))
        a, b = self.segments(center, candidates).transpose(1, 0, 2)
        v = b - a
        # A remotely located host can be nearest through a neighboring image.
        shifts = np.indices((3, 3, 3)).reshape(3, -1).T - 1
        a = a[:, None, :] + shifts * self.lengths
        t = np.clip(-np.einsum("ikj,ij->ik", a, v) / np.einsum("ij,ij->i", v, v)[:, None], 0, 1)
        distances = np.linalg.norm(a + t[:, :, None] * v[:, None, :], axis=2).min(axis=1)
        k = distances.argmin()
        return int(candidates[k]), float(distances[k])


def aperture_events(segments, numbers, rim):
    """Intersect host segments with the six oriented triangles of the actual oxygen rim."""
    a, b = segments.transpose(1, 0, 2)
    raw = []
    flags = set()
    for triangle, (u, v) in enumerate(zip(rim, np.roll(rim, -1, axis=0)), 1):
        normal = np.cross(u, v)
        area = np.linalg.norm(normal)
        check(area > TOL, "A CD aperture triangle is degenerate")
        normal /= area
        # Map into triangle coordinates. The third weight is at the aperture center.
        basis = np.array([u, v])
        inv_gram = np.linalg.inv(basis @ basis.T)
        w0 = a @ basis.T @ inv_gram
        w1 = b @ basis.T @ inv_gram
        w0 = np.column_stack((w0, 1 - w0.sum(axis=1)))
        w1 = np.column_stack((w1, 1 - w1.sum(axis=1)))
        da, db = a @ normal, b @ normal
        for k in np.flatnonzero((np.minimum(da, db) <= TOL) & (np.maximum(da, db) >= -TOL)):
            if abs(da[k]) <= TOL and abs(db[k]) <= TOL:
                # Clip this coplanar segment to the triangle's barycentric half-spaces.
                lo, hi = 0., 1.
                for q, p in zip(w0[k], w1[k]):
                    if abs(p-q) <= TOL:
                        if q < -TOL:
                            lo = 2.
                            break
                    elif p > q:
                        lo = max(lo, (-TOL-q)/(p-q))
                    else:
                        hi = min(hi, (-TOL-q)/(p-q))
                if lo <= hi:
                    flags.add("coplanar_contact")
                continue
            t = da[k] / (da[k] - db[k])
            if t < -TOL or t > 1 + TOL:
                continue
            t = float(np.clip(t, 0, 1))
            weights = w0[k] + t * (w1[k] - w0[k])
            if weights.min() < -TOL:
                continue
            if weights[2] <= TOL:
                flags.add("outer_rim_contact")
                continue
            point = a[k] + t * (b[k] - a[k])
            side = 0
            if t <= TOL:
                side = int(np.sign(db[k]))
            elif t >= 1 - TOL:
                side = int(np.sign(da[k]))
            raw.append((point, int(numbers[k]), triangle, side))
    return raw, flags


def unique_crossings(events):
    """Merge shared-face edge hits and retain a backbone vertex only if it crosses."""
    clusters = []
    for event in events:
        for group in clusters:
            if np.linalg.norm(event[0] - group[0][0]) <= MERGE_TOL:
                group.append(event)
                break
        else:
            clusters.append([event])
    crossings, touches = [], False
    for group in clusters:
        sides = {event[3] for event in group}
        # Endpoint-only hits need opposite sides of at least one common oriented face.
        face_sides = {}
        for _, _, face, side in group:
            face_sides.setdefault(face, set()).add(side)
        if 0 in sides or any({-1, 1} <= x for x in face_sides.values()):
            crossings.append((group[0][0], sorted({event[1] for event in group}),
                              sorted({event[2] for event in group})))
        else:
            touches = True
    return crossings, touches


def classify_aperture(host, center, rim):
    candidates = host.local(center, np.linalg.norm(rim, axis=1).max() + MERGE_TOL)
    repeated = candidates[host.region[candidates] == 0]
    events, flags = aperture_events(host.segments(center, repeated), repeated, rim)
    hits, endpoint = unique_crossings(events)
    nrepeat, ncap = len(hits), None
    if not nrepeat:
        caps = candidates[host.region[candidates] != 0]
        cap_events, cap_flags = aperture_events(host.segments(center, caps), caps, rim)
        # Include a backbone/cap junction hit if the edges together cross at the vertex.
        hits, endpoint = unique_crossings(events + cap_events)
        flags.update(cap_flags)
        ncap = len(hits)
    if endpoint:
        flags.add("endpoint_touch")
    if len(hits) > 1:
        status = "multiple_crossings"
    elif nrepeat:
        status = "threaded"
    elif ncap:
        status = "on_host_end_cap"
    else:
        status = "no_host_crossing"
    return status, hits, nrepeat, ncap, flags


def review_plot(path, rim, cd_segments, local, region, hits, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    _, _, view = np.linalg.svd(rim, full_matrices=False)
    rim_r = np.vstack([rim, rim[0]]) @ view.T
    fig, panels = plt.subplots(1, 2, figsize=(9.6, 4.8), layout="constrained")
    for ax, dims, title in zip(panels, ((0, 1), (0, 2)), ("Along the pore axis", "Side view")):
        cd = (cd_segments @ view.T)[..., list(dims)]
        ax.add_collection(LineCollection(cd, colors="#aab1b8", linewidths=.5, alpha=.55))
        rr = rim_r[:, list(dims)]
        for a, b in zip(rr[:-1], rr[1:]):
            ax.add_patch(Polygon([[0, 0], a, b], color="#57a9c5", alpha=.17))
        ax.plot(*rr.T, color="#17627d", lw=1.2, marker="o", markersize=3)
        for i, point in enumerate(rr[:-1], 1):
            ax.annotate(str(i), point, xytext=(4, 4), textcoords="offset points",
                        color="#125774", fontsize=7)
        lines = (local @ view.T)[..., list(dims)]
        ax.add_collection(LineCollection(lines[region == 0], colors="#bf432b", linewidths=1.6))
        ax.add_collection(LineCollection(lines[region != 0], colors="#783a9e", linewidths=1.6))
        if len(hits):
            a = (np.array([h[0] for h in hits]) @ view.T)[:, list(dims)]
            ax.scatter(*a.T, marker="x", s=42, color="#17232d", zorder=5)
        ax.set(xlim=(-17, 17), ylim=(-17, 17), aspect="equal", title=title,
               xlabel="Local coordinate (Å)", ylabel="Local coordinate (Å)")
        ax.grid(alpha=.18)
        if not len(local):
            ax.text(.5, .94, "No host bond near the pore", ha="center", va="top",
                    transform=ax.transAxes, fontsize=8)
    handles = [Line2D([], [], color=color, label=name) for color, name in (
        ("#17627d", "Six bridge oxygens"), ("#aab1b8", "CD bonds"),
        ("#bf432b", "Host PEG repeat"), ("#783a9e", "Host PEG end cap"))]
    panels[0].legend(handles=handles, loc="lower left", fontsize=7)
    fig.suptitle(label, fontsize=11)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def id_text(ids):
    return " ".join(map(str, ids))


def run(path, output):
    print(f"Reading Atoms and Bonds from {path}", flush=True)
    model = read_model(path)
    print(f"Validated {model.topology['covalent_components']} covalent components and "
          f"{model.topology['backbone_bonds_checked']} PEG backbone bonds", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    fields = ("cd_molecule_id", "host_peg_molecule_id", "host_chain_index", "cd_index_on_host",
              "status", "repeat_crossings", "end_cap_crossings", "oxygen_atom_ids",
              "pore_center_x", "pore_center_y", "pore_center_z", "oxygen_rim_crosses_periodic_boundary",
              "crossings", "geometric_flags")
    review_fields = fields + ("cd_atom_ids", "local_host_atom_ids", "nearest_host_bond_atom_ids",
                              "nearest_host_bond_distance_to_center_A", "plot")
    totals, regions = Counter(), Counter()
    review, images = [], 0
    with (output / "rings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for j, edges in enumerate(model.host_edges):
            host_id = j * MOLECULES_PER_CHAIN + 1
            host = HostBonds(model, edges)
            for cd_index in range(1, CDS_PER_CHAIN + 1):
                cd_id = host_id + cd_index
                cd_atoms = model.atoms(cd_id)
                oxygens = cd_atoms[OXYGEN_RANKS - 1]
                center, rim, wraps = aperture(model, oxygens)
                images += wraps
                status, hits, nrepeat, ncap, flags = classify_aperture(host, center, rim)
                totals[status] += 1
                if ncap:
                    for _, indexes, _ in hits:
                        names = sorted({REGIONS[host.region[k]] for k in indexes if host.region[k]})
                        regions.update(names)
                details = [{
                    "xyz": (point + center + model.low).tolist(),
                    "host_bonds": [{"region": REGIONS[host.region[k]],
                                    "atom_ids": model.ids[host.edges[k]].tolist()} for k in indexes],
                    "triangles": faces,
                } for point, indexes, faces in hits]
                row = dict(zip(fields, (cd_id, host_id, j+1, cd_index, status, nrepeat, ncap,
                                        id_text(model.ids[oxygens]), *(center+model.low), int(wraps),
                                        json.dumps(details, separators=(",", ":")), " ".join(sorted(flags)))))
                writer.writerow(row)
                if status == "threaded" and not flags:
                    continue
                near, distance = host.nearest(center)
                local_ids = host.local(center, 16.)
                local = host.segments(center, local_ids)
                cd_edges = model.molecule_edges(cd_id)
                cd_segments = minimum_image(model.xyz[cd_edges] - center, model.lengths)
                sub = output / "review"
                sub.mkdir(exist_ok=True)
                fig = sub / f"cd_{cd_id:05d}_peg_{host_id:05d}.png"
                review_plot(fig, rim, cd_segments, local, host.region[local_ids], hits,
                            f"CD {cd_id} / host PEG {host_id}   |   {status}   |   rim wraps: {wraps}")
                review.append({**row, "cd_atom_ids": id_text(model.ids[cd_atoms]),
                               "local_host_atom_ids": id_text(np.unique(model.ids[host.edges[local_ids]])),
                               "nearest_host_bond_atom_ids": id_text(model.ids[host.edges[near]]),
                               "nearest_host_bond_distance_to_center_A": distance,
                               "plot": str(fig.relative_to(output))})
            if (j + 1) % 20 == 0:
                print(f"Checked {j+1}/{CHAINS} hosts; {len(review)} review cases", flush=True)
    check(sum(totals.values()) == CHAINS * CDS_PER_CHAIN, "Total ring count mismatch")
    with (output / "review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=review_fields)
        writer.writeheader()
        writer.writerows(review)
    summary = {
        "input": str(path.resolve()), "status_counts": {key: totals[key] for key in STATUSES},
        "total_rings": sum(totals.values()), "oxygen_rims_crossing_periodic_boundary": images,
        "box_origin_A": model.low.tolist(), "box_lengths_A": model.lengths.tolist(),
        "intersection_tolerance": TOL, "merge_distance_A": MERGE_TOL,
        "end_cap_crossing_regions": dict(regions), "review_count": len(review),
        "review_cd_molecule_ids": [r["cd_molecule_id"] for r in review], "topology": model.topology,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "topology"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="LAMMPS data file (atom_style full, orthogonal periodic box)")
    parser.add_argument("--output-dir", type=Path, help="Defaults to <data stem>_cd_threading beside the input.")
    args = parser.parse_args()
    output = args.output_dir or args.data.with_name(args.data.stem + "_cd_threading")
    run(args.data, output)


if __name__ == "__main__":
    main()
