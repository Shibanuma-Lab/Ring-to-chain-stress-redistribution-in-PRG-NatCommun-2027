#!/usr/bin/env python3
"""Bend near-straight, threaded PEG/CD units in a fully periodic orthogonal box (Å).

Use the same 5160-atom PEG and 262-atom CD templates and within-molecule atom
ranks as check_cd_threading.py. Every PEG is followed by the same number of CDs.
The box lengths, atom order, number of PEGs and CDs per PEG can vary.
Defaults reproduce the original 74-control, 414-sample local-bend protocol.
Targets in Å: centerline clearance 21.9; inter-unit atom clearance 2.65.
Run: python3 optimize_local_bend.py INPUT.data -o OUTPUT.data
All non-coordinate sections are copied verbatim, including any velocities.
"""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

# Small local least-squares problems slow down considerably with a threaded BLAS.
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

import check_cd_threading as qa

PEG, CD = qa.PEG_SIZE, qa.CD_SIZE
N_CONTROLS, N_SAMPLES = 74, 414
CENTER_TARGET, ATOM_TARGET = 21.9, 2.65


def projection(x):
    center = x.mean(axis=1)
    relative = x - center[:, None, :]
    _, axes = np.linalg.eigh(np.einsum("gni,gnj->gij", relative, relative))
    axis = axes[:, :, -1]
    s = np.einsum("gni,gi->gn", relative, axis)
    s0 = s.min(axis=1) - 3.0
    length = s.max(axis=1) + 3.0 - s0
    return dict(x=x, s=s, s0=s0, length=length, center=center, axis=axis)


def knots():
    return np.r_[np.zeros(4), np.linspace(0, 1, N_CONTROLS - 2)[1:-1], np.ones(4)]


def setup(data):
    u = np.linspace(0, 1, N_SAMPLES)
    basis = BSpline.design_matrix(u, knots(), 3)
    s = data["s0"][:, None] + data["length"][:, None] * u
    base = data["center"][:, None, :] + s[:, :, None] * data["axis"][:, None, :]
    return basis, s, base


def coordinates(data, ctrl):
    raw, axis, s = data["x"], data["axis"], data["s"]
    n_chains, unit_size = raw.shape[:2]
    n_rings = (unit_size - PEG) // CD
    rings = raw[:, PEG:].reshape(n_chains, n_rings, CD, 3)
    center_rings = rings.mean(axis=2)
    s_ring = s[:, PEG:].reshape(n_chains, n_rings, CD).mean(axis=2)
    x_eval = np.concatenate([raw[:, :PEG], center_rings], axis=1)
    se = np.concatenate([s[:, :PEG], s_ring], axis=1)
    u = (se - data["s0"][:, None]) / data["length"][:, None]
    qa.check(
        np.all((u >= 0) & (u <= 1)), "Axial coordinates fall outside the spline domain"
    )
    disp = np.empty_like(x_eval)
    deriv = np.empty_like(x_eval)
    for g in range(n_chains):
        spline = BSpline(knots(), ctrl[g], 3)
        disp[g] = spline(u[g])
        deriv[g] = spline.derivative()(u[g]) / data["length"][g]
    tangent = axis[:, None, :] + deriv
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True)
    # Shortest rotation from the original axis to each fitted local tangent.
    k = np.cross(axis[:, None, :], tangent)
    c = np.einsum("gi,gni->gn", axis, tangent)
    qa.check(
        c.min() > 0.40,
        "Local tangent exceeds the original bend range for this initial geometry",
    )
    old_straight = data["center"][:, None, :] + se[:, :, None] * axis[:, None, :]
    rot = x_eval - old_straight
    a = np.cross(k, rot)
    rotated = rot + a + np.cross(k, a) / (1 + c[:, :, None])
    new_eval = old_straight + disp + rotated
    # Every atom in a CD gets its ring center's rotation, keeping the CD rigid.
    off = rings - center_rings[:, :, None, :]
    kr = k[:, PEG:, None, :]
    a = np.cross(kr, off)
    moved = off + a + np.cross(kr, a) / (1 + c[:, PEG:, None, None])
    new_ring = new_eval[:, PEG:, None, :] + moved
    return np.concatenate(
        [new_eval[:, :PEG], new_ring.reshape(n_chains, n_rings * CD, 3)], axis=1
    )


def neighbors(x, cutoff, lengths, contour=None):
    """Candidate pairs and displacement vectors in the minimum periodic image."""
    width = x.shape[1]
    wrapped = qa.wrap_box(x.reshape(-1, 3), lengths)
    i, j = (
        cKDTree(wrapped, boxsize=lengths).query_pairs(cutoff, output_type="ndarray").T
    )
    keep = (i // width) != (j // width)
    same = np.flatnonzero(~keep)
    if contour is not None:
        keep[same] = np.abs(contour.ravel()[i[same]] - contour.ravel()[j[same]]) > 38.0
    else:
        # Same-unit contacts between separate molecules can be guarded in the fine fit.
        rank_i, rank_j = i[same] % width, j[same] % width
        mol_i = np.where(rank_i < PEG, 0, 1 + (rank_i - PEG) // CD)
        mol_j = np.where(rank_j < PEG, 0, 1 + (rank_j - PEG) // CD)
        keep[same] = mol_i != mol_j
    i, j = i[keep], j[keep]
    return i, j, qa.minimum_image(wrapped[i] - wrapped[j], lengths)


def bend_centerlines(data, lengths):
    """Fit cubic displacements using separation, arc length, smoothness and anchoring."""
    n_chains = len(data["x"])
    B, s, base = setup(data)
    BT = B.T.tocsr()
    ds = np.diff(s, axis=1)
    params = np.zeros((n_chains, N_CONTROLS, 3))
    allowed = np.zeros((n_chains, N_CONTROLS), dtype=bool)
    target = CENTER_TARGET
    last = np.inf

    def to_points(U):
        flat = np.ascontiguousarray(U.transpose(1, 0, 2)).reshape(N_CONTROLS, -1)
        return (B @ flat).reshape(N_SAMPLES, n_chains, 3).transpose(1, 0, 2)

    def transpose_points(U):
        flat = np.ascontiguousarray(U.transpose(1, 0, 2)).reshape(N_SAMPLES, -1)
        return (BT @ flat).reshape(N_CONTROLS, n_chains, 3).transpose(1, 0, 2)

    for step in range(14):
        start = to_points(params)
        x = base + start
        cutoff = target + 10.0
        i, j, d = neighbors(x, cutoff, lengths, s)
        length = np.linalg.norm(d, axis=1)
        within = length < target + 2.5
        for p in (i[within], j[within]):
            for g, q in zip(p // N_SAMPLES, p % N_SAMPLES):
                allowed[g, B.indices[B.indptr[q] : B.indptr[q + 1]]] = True
        print(
            "Round",
            step,
            "minimum",
            length.min(initial=np.inf),
            "below",
            [(q, int(np.count_nonzero(length < q))) for q in (12, 16, 18, 20, target)],
            "active controls",
            allowed.sum(),
            flush=True,
        )
        bad = np.maximum(target - length, 0.0)
        loss = float(bad @ bad)
        if loss < 0.15 or abs(last - loss) < 0.002:
            break
        last = loss
        sel = np.flatnonzero(allowed.ravel())
        delta_bound = 2.65
        assert 2 * np.sqrt(3) * delta_bound < cutoff - target

        def value(adjust):
            ctrl = params.copy()
            ctrl.reshape(-1, 3)[sel] += adjust.reshape(-1, 3)
            motion = to_points(ctrl)
            delta = motion.reshape(-1, 3) - start.reshape(-1, 3)
            diff = d + delta[i] - delta[j]
            r = np.linalg.norm(diff, axis=1)
            gap = np.minimum(r - target, 0.0)
            f = (gap / np.maximum(r, 1.0e-12))[:, None] * diff
            grad = np.stack(
                [
                    np.bincount(i, a, minlength=n_chains * N_SAMPLES)
                    - np.bincount(j, a, minlength=n_chains * N_SAMPLES)
                    for a in f.T
                ],
                axis=1,
            ).reshape(n_chains, N_SAMPLES, 3)
            edge = np.diff(base + motion, axis=1)
            e = np.linalg.norm(edge, axis=2)
            stretch = e - ds
            stretch_weight = 32.0
            tension = (stretch_weight * stretch / e)[:, :, None] * edge
            grad[:, 1:] += tension
            grad[:, :-1] -= tension
            second = np.diff(ctrl, n=2, axis=1)
            smooth = 0.43
            amplitude = 0.002
            gctrl = transpose_points(grad) + amplitude * ctrl
            gctrl[:, :-2] += smooth * second
            gctrl[:, 1:-1] -= 2 * smooth * second
            gctrl[:, 2:] += smooth * second
            loss = 0.5 * (
                gap @ gap
                + stretch_weight * np.sum(stretch**2)
                + smooth * np.sum(second**2)
                + amplitude * np.sum(ctrl**2)
            )
            return loss, gctrl.reshape(-1, 3)[sel].ravel()

        result = minimize(
            value,
            np.zeros(3 * len(sel)),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-delta_bound, delta_bound)] * (3 * len(sel)),
            options={"maxiter": 95, "ftol": 1e-8, "gtol": 0.001, "maxls": 28},
        )
        params.reshape(-1, 3)[sel] += result.x.reshape(-1, 3)
    return params


def refine_atom_contacts(data, ctrl, lengths):
    """Adjust only spline controls supporting short contacts or stretched PEG bonds."""
    n_chains, unit_size = data["x"].shape[:2]
    n_rings = (unit_size - PEG) // CD
    target = ATOM_TARGET
    original = data["x"].reshape(-1, 3)
    peg_bonds = data["peg_bonds"]
    original_lengths = np.linalg.norm(
        original[peg_bonds[:, 0]] - original[peg_bonds[:, 1]], axis=1
    )
    axial_positions = data["s"].copy()
    axial_positions[:, PEG:] = np.repeat(
        axial_positions[:, PEG:].reshape(n_chains, n_rings, CD).mean(axis=2), CD, axis=1
    )
    u = (axial_positions - data["s0"][:, None]) / data["length"][:, None]
    ubasis = BSpline(knots(), np.eye(N_CONTROLS), 3)
    dbasis = ubasis.derivative()
    for step in range(10):
        new = coordinates(data, ctrl).reshape(-1, 3)
        i, j, d = neighbors(new.reshape(n_chains, unit_size, 3), 3.45, lengths)
        inter = i // unit_size != j // unit_size
        r = np.linalg.norm(d, axis=1)
        selected = np.flatnonzero(inter)
        delta = (
            np.linalg.norm(new[peg_bonds[:, 0]] - new[peg_bonds[:, 1]], axis=1)
            - original_lengths
        )
        close_counts = np.array(
            [
                int(np.count_nonzero(r[selected] < t))
                for t in (1.5, 2, 2.5, target - 0.002)
            ]
        )
        print(
            "Atom step",
            step,
            "inter min/counts",
            r[selected].min(initial=np.inf),
            close_counts,
            "max bond gap",
            abs(delta).max(),
            "# bond >.03",
            (abs(delta) > 0.03).sum(),
            flush=True,
        )
        if close_counts[-1] == 0 and abs(delta).max() < 0.0305:
            break
        collision_atoms = np.r_[
            i[selected[r[selected] < target - 0.0005]],
            j[selected[r[selected] < target - 0.0005]],
        ]
        stretchy_atoms = peg_bonds[np.abs(delta) > 0.030].ravel()
        seeds = np.unique(np.r_[collision_atoms, stretchy_atoms])
        row = BSpline.design_matrix(u.ravel()[seeds], knots(), 3)
        affected = (
            row.indices.reshape(-1, 4) + N_CONTROLS * (seeds // unit_size)[:, None]
        ).ravel()
        groups_by_ctrl = np.zeros(n_chains * N_CONTROLS, dtype=bool)
        groups_by_ctrl[affected] = True
        ids = np.flatnonzero(groups_by_ctrl)
        interest = groups_by_ctrl.reshape(n_chains, N_CONTROLS)
        by_group = np.any(interest, axis=1)
        relevant = np.flatnonzero(by_group)
        contact_inter = inter & (by_group[i // unit_size] | by_group[j // unit_size])
        # Include local pre-existing short contacts as guards against further shortening.
        contact_intra = ~inter & (r < 1.30) & by_group[i // unit_size]
        contact_select = contact_inter | contact_intra
        i, j, d, r, inter = (
            i[contact_select],
            j[contact_select],
            d[contact_select],
            r[contact_select],
            inter[contact_select],
        )
        contact_targets = np.where(inter, target, np.minimum(1.30, r - 0.008))
        contact_weights = np.where(inter, 20.0, 5.0)
        bind = by_group[peg_bonds[:, 0] // unit_size]
        # Limit redundant bonds using each active cubic control's exact support.
        knot_vector = knots()
        for g in relevant:
            ids_g = np.flatnonzero(interest[g])
            rowg = np.flatnonzero(peg_bonds[:, 0] // unit_size == g)
            selected = u.ravel()[peg_bonds[rowg]]
            mask = (selected[:, :, None] >= knot_vector[ids_g]) & (
                selected[:, :, None] <= knot_vector[ids_g + 4]
            )
            bind[rowg] = mask.any(axis=(1, 2))
        ii, jj = peg_bonds[bind].T
        nearest = np.r_[i, j, ii, jj]
        atoms, inv = np.unique(nearest, return_inverse=True)
        i, j, ii, jj = np.split(inv, np.cumsum([len(i), len(j), len(ii)]))
        chain_ids = atoms // unit_size
        at = u.ravel()[atoms]
        base = (
            data["center"][chain_ids]
            + axial_positions.ravel()[atoms, None] * data["axis"][chain_ids]
        )
        raw_rel = original[atoms] - base
        axes = data["axis"][chain_ids]
        B = BSpline.design_matrix(at, knots(), 3)
        basis_columns = B.indices.reshape(-1, 4)
        assert np.all(np.diff(B.indptr) == 4)
        derivative_values = np.take_along_axis(
            dbasis(at), basis_columns, axis=1
        ).ravel() / np.repeat(data["length"][chain_ids], 4)
        control_columns = (basis_columns + chain_ids[:, None] * N_CONTROLS).ravel()
        P = csr_matrix(
            (B.data, control_columns, B.indptr),
            shape=(len(atoms), n_chains * N_CONTROLS),
        )
        D = csr_matrix(
            (derivative_values, control_columns, B.indptr),
            shape=(len(atoms), n_chains * N_CONTROLS),
        )
        PT = P.T.tocsr()
        DT = D.T.tocsr()
        reference_positions = new[atoms]
        unit = np.eye(3)
        reference_lengths = original_lengths[bind]

        def model(c):
            f = c.reshape(-1, 3)
            tan = axes + D @ f
            size = np.linalg.norm(tan, axis=1)
            ta = tan / size[:, None]
            k = np.cross(axes, ta)
            co = 1 + np.einsum("ni,ni->n", axes, ta)
            a = np.cross(k, raw_rel)
            bb = np.cross(k, a)
            x = base + P @ f + raw_rel + a + bb / co[:, None]
            dt = (unit[None] - ta[:, :, None] * ta[:, None, :]) / size[:, None, None]
            dk = np.cross(axes[:, None, :], dt)
            dc = np.einsum("ni,nki->nk", axes, dt)
            da = np.cross(dk, raw_rel[:, None, :])
            db = np.cross(dk, a[:, None, :]) + np.cross(k[:, None, :], da)
            jac = (
                da
                + db / co[:, None, None]
                - bb[:, None, :] * dc[:, :, None] / co[:, None, None] ** 2
            )
            return x, jac

        check, _ = model(ctrl)
        assert np.max(np.abs(check - reference_positions), initial=0) < 4e-10

        def cost(z):
            dz = np.zeros((n_chains * N_CONTROLS, 3))
            dz[ids] = z.reshape(-1, 3)
            dz = dz.reshape(n_chains, N_CONTROLS, 3)
            x, jac = model(ctrl + dz)
            motion = x - reference_positions
            q = d + motion[i] - motion[j]
            r2 = np.linalg.norm(q, axis=1)
            reject = np.minimum(0.0, r2 - contact_targets)
            f = (contact_weights * reject / np.maximum(1e-10, r2))[:, None] * q
            bd = x[ii] - x[jj]
            bl = np.linalg.norm(bd, axis=1)
            err = bl - reference_lengths
            bond_weight = 62.0
            force = (bond_weight * err / bl)[:, None] * bd
            ld = len(atoms)
            g = np.stack(
                [
                    np.bincount(i, a, minlength=ld)
                    - np.bincount(j, a, minlength=ld)
                    + np.bincount(ii, b, minlength=ld)
                    - np.bincount(jj, b, minlength=ld)
                    for a, b in zip(f.T, force.T)
                ],
                axis=1,
            )
            dg = np.einsum("nki,ni->nk", jac, g)
            dd = np.diff(dz, n=2, axis=1)
            smooth = 0.2
            anchor = 0.1
            grad = (PT @ g + DT @ dg).reshape(n_chains, N_CONTROLS, 3) + anchor * dz
            grad[:, :-2] += smooth * dd
            grad[:, 1:-1] -= 2 * smooth * dd
            grad[:, 2:] += smooth * dd
            return 0.5 * (
                np.dot(contact_weights, reject**2)
                + bond_weight * np.dot(err, err)
                + smooth * np.sum(dd**2)
                + anchor * (z @ z)
            ), grad.reshape(-1, 3)[ids].ravel()

        fit = minimize(
            cost,
            np.zeros(3 * len(ids)),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1.8, 1.8)] * (3 * len(ids)),
            options={"maxiter": 100, "gtol": 0.0006, "ftol": 2e-10},
        )
        ctrl.reshape(-1, 3)[ids] += fit.x.reshape(-1, 3)
    return ctrl


def atoms_section(stream):
    for line in stream:
        if line.partition(b"#")[0].strip() == b"Atoms":
            return
    raise ValueError("Missing Atoms section")


def atom_blocks(stream, count, block_size=32768):
    """Yield raw rows, retaining blank lines and comments for round-trip writing."""
    while count:
        lines, records, indexes = [], [], []
        while len(records) < min(count, block_size):
            line = stream.readline()
            if not line:
                raise ValueError("Truncated Atoms section")
            lines.append(line)
            fields = line.partition(b"#")[0].split()
            if fields:
                qa.check(
                    len(fields) in (7, 10),
                    "Expected atom_style full with optional image flags",
                )
                records.append(fields)
                indexes.append(len(lines) - 1)
        yield lines, records, indexes
        count -= len(records)


def read_positions(source, model, id_order):
    sorted_ids = model.ids[id_order]
    xyz = np.empty_like(model.xyz)
    with source.open("rb") as stream:
        atoms_section(stream)
        for _, rows, _ in atom_blocks(stream, len(xyz)):
            ids = np.array([int(row[0]) for row in rows])
            positions = np.array([row[4:7] for row in rows], dtype=float) - model.low
            images = np.array([row[7:] or (0, 0, 0) for row in rows], dtype=np.int64)
            xyz[id_order[np.searchsorted(sorted_ids, ids)]] = (
                positions + model.lengths * images
            )
    # For wrapped-only files, rebuild each connected molecule along real bonds.
    i, j = model.edges.T
    delta = xyz[j] - xyz[i]
    if np.any(np.abs(delta) > model.lengths / 2):
        n = len(xyz)
        roots = model.starts[:-1]
        left = np.r_[i, np.full(len(roots), n)]
        right = np.r_[j, roots]
        graph = coo_matrix(
            (np.ones(len(left), np.int8), (left, right)), shape=(n + 1, n + 1)
        ).tocsr()
        order, parent = breadth_first_order(graph, n, directed=False)
        qa.check(len(order) == n + 1, "Disconnected molecule in bond graph")
        parent = parent[:n].copy()
        parent[roots] = roots
        offsets = qa.minimum_image(xyz - xyz[parent], model.lengths)
        # Parallel prefix sum up each predecessor tree.
        while np.any(parent != parent[parent]):
            offsets += offsets[parent]
            parent = parent[parent]
        xyz = xyz[parent] + offsets
        qa.check(
            np.all(np.abs(xyz[j] - xyz[i]) < model.lengths / 2),
            "Cannot unwrap a periodic molecular cycle",
        )
    return xyz


def check_rings(model, unwrapped=None):
    """Return per-CD status and pore centers, and align input CD images to their own host."""
    statuses, centers = {}, []
    rings = model.topology["cd_molecules"] // len(model.host_edges)
    for g, regions in enumerate(model.host_edges):
        host = qa.HostBonds(model, regions)
        host_id = g * (rings + 1) + 1
        for cd in range(host_id + 1, host_id + rings + 1):
            first, last = model.starts[cd - 1 : cd + 1]
            oxygen = first + qa.OXYGEN_RANKS - 1
            center, rim, _ = qa.aperture(model, oxygen)
            status, hits, _, _, _ = qa.classify_aperture(host, center, rim)
            statuses[cd] = status
            centers.append(center)
            if unwrapped is not None:
                edge = hits[0][1][0] if hits else host.nearest(center)[0]
                host_mid = unwrapped[host.edges[edge]].mean(axis=0)
                ring_center = unwrapped[oxygen].mean(axis=0)
                shift = np.rint((host_mid - ring_center) / model.lengths)
                unwrapped[first:last] += shift * model.lengths
    return statuses, np.array(centers)


def spacing(x, lengths, centers, rings):
    i, j, delta = neighbors(x, 3.45, lengths)
    inter = (i // x.shape[1]) != (j // x.shape[1])
    d = np.linalg.norm(delta, axis=1)
    between = d[inter]
    peg_cd = ~inter & ((i % x.shape[1] < PEG) != (j % x.shape[1] < PEG))
    result = {
        "inter_unit_min_A_within_3.45_A": float(between.min())
        if between.size
        else None,
        "inter_unit_pairs_below_2.5_A": int((between < 2.5).sum()),
        "inter_unit_pairs_below_target_minus_0.002_A": int(
            (between < ATOM_TARGET - 0.002).sum()
        ),
        "same_unit_PEG_CD_pairs_below_1_A": int((d[peg_cd] < 1.0).sum()),
    }
    if len(x) > 1:
        tree = cKDTree(centers, boxsize=lengths)
        ds, idx = tree.query(centers, k=rings + 1)
        host = np.arange(len(centers)) // rings
        pick = (host[idx] != host[:, None]).argmax(axis=1)
        near = ds[np.arange(len(centers)), pick]
        a, b = tree.query_pairs(15.0, output_type="ndarray").T
        pairs = (host[a] != host[b]) & (
            np.linalg.norm(qa.minimum_image(centers[a] - centers[b], lengths), axis=1)
            < 15.0
        )
        result.update(
            min_inter_host_pore_A=float(near.min()),
            median_nearest_inter_host_pore_A=float(np.median(near)),
            inter_host_pore_pairs_below_15_A=int(pairs.sum()),
        )
    return result


def write_data(source, target, model, xyz, id_order):
    sorted_ids = model.ids[id_order]
    xyz = xyz.reshape(-1, 3)
    with (
        source.open("rb") as src,
        tempfile.NamedTemporaryFile(
            dir=target.parent, prefix="." + target.name + ".", delete=False
        ) as dst,
    ):
        tmp = Path(dst.name)
        try:
            for line in src:
                dst.write(line)
                if line.partition(b"#")[0].strip() == b"Atoms":
                    break
            for lines, rows, indexes in atom_blocks(src, len(xyz)):
                ids = np.array([int(row[0]) for row in rows])
                coords = xyz[id_order[np.searchsorted(sorted_ids, ids)]]
                images = np.floor(coords / model.lengths).astype(np.int64)
                wrapped = np.round(coords - images * model.lengths + model.low, 9)
                right = wrapped >= model.low + model.lengths
                wrapped -= model.lengths * right
                images += right
                for row, index, pos, img in zip(rows, indexes, wrapped, images):
                    comment = lines[index].partition(b"#")[2].rstrip(b"\r\n")
                    suffix = b" #" + comment if comment else b""
                    x, y, z = pos
                    ix, iy, iz = img
                    lines[index] = (
                        b" ".join(row[:4])
                        + f" {x:.9f} {y:.9f} {z:.9f} {ix} {iy} {iz}".encode()
                        + suffix
                        + b"\n"
                    )
                dst.writelines(lines)
            shutil.copyfileobj(src, dst, length=4 << 20)
            dst.flush()
            os.fsync(dst.fileno())
            # Publish only a complete file; a concurrent writer cannot be overwritten.
            os.link(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)


def run(source, target):
    if target.exists() or target.is_symlink():
        raise FileExistsError(
            f"Output already exists: {target}. Choose another output name."
        )
    print(f"Reading {source} and validating molecule IDs and bonds", flush=True)
    model = qa.read_model(source, infer_layout=True)
    order = np.argsort(model.ids)
    xyz = read_positions(source, model, order)
    n_chains = len(model.host_edges)
    rings = model.topology["cd_molecules"] // n_chains
    print(
        f"Checking initial threading: {n_chains} PEGs, {rings} CDs per PEG", flush=True
    )
    before, centers = check_rings(model, xyz)
    data = projection(xyz.reshape(n_chains, -1, 3))
    data["peg_bonds"] = model.input_peg_bonds
    initial = spacing(data["x"], model.lengths, centers, rings)
    print("Initial spacing:", json.dumps(initial), flush=True)
    ctrl = bend_centerlines(data, model.lengths)
    ctrl = refine_atom_contacts(data, ctrl, model.lengths)
    new = coordinates(data, ctrl)
    # Verify at output precision and with the same six-oxygen criterion as the standalone checker.
    flat = new.reshape(-1, 3)
    model.xyz = qa.wrap_box(
        np.round(qa.wrap_box(flat, model.lengths) + model.low, 9) - model.low,
        model.lengths,
    )
    after, centers = check_rings(model)
    final = spacing(new, model.lengths, centers, rings)
    old_axes = data["axis"]
    new_axes = projection(new)["axis"]
    axis_cos = np.clip(np.abs(np.einsum("ij,ij->i", old_axes, new_axes)), 0.0, 1.0)
    i, j = model.edges.T
    bond_change = np.abs(
        np.linalg.norm(flat[i] - flat[j], axis=1)
        - np.linalg.norm(xyz[i] - xyz[j], axis=1)
    )
    bad = {
        cd: (before[cd], status)
        for cd, status in after.items()
        if status in ("no_host_crossing", "multiple_crossings") and status != before[cd]
    }
    result = dict(
        before=initial,
        after=final,
        before_threading=dict(Counter(before.values())),
        after_threading=dict(Counter(after.values())),
        new_threading_failures=bad,
        max_bond_length_change_A=float(bond_change.max()),
        max_axis_rotation_deg=float(np.degrees(np.arccos(axis_cos)).max()),
    )
    print(json.dumps(result, indent=2), flush=True)
    if bad:
        raise ValueError(
            "New missing or multiple host crossings; see CD molecule IDs above"
        )
    if final["inter_unit_pairs_below_target_minus_0.002_A"]:
        raise ValueError(
            "The original local-bend settings did not achieve the inter-unit atom clearance"
        )
    write_data(source, target, model, new, order)
    print(f"Saved {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="initial LAMMPS full-style data file")
    parser.add_argument(
        "-o", "--output", type=Path, help="new file (default: INPUT_local_bend.data)"
    )
    args = parser.parse_args()
    target = args.output or args.input.with_name(args.input.stem + "_local_bend.data")
    try:
        run(args.input, target)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
