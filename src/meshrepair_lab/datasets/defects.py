"""Controlled hole-punching and synthetic defect constructors for M1 benchmark & testing.

Explicitly constructs the three-region partition (Review Principle #5):
- `gt_missing_face_mask`: GT faces deleted to create the hole
- `damaged_boundary_ring_vertex_mask`: local k-ring neighborhood around the hole boundary
- `damaged_protected_vertex_mask` / `damaged_protected_face_mask`: trusted untouched regions
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from meshrepair_lab.core.geometry import dihedral_angles_and_sharp_edges, face_normals_and_areas
from meshrepair_lab.core.topology import (
    connected_components,
    detect_boundary_edges,
    detect_non_manifold_edges,
    detect_non_manifold_vertices,
    extract_boundary_loops,
    face_face_adjacency,
    k_ring_vertices,
)


@dataclass
class HoleSample:
    """Paired GT and single-hole damaged mesh with exact three-region masks."""

    gt_vertices: np.ndarray
    gt_faces: np.ndarray
    damaged_vertices: np.ndarray
    damaged_faces: np.ndarray
    gt_missing_face_mask: np.ndarray  # bool (F_gt,)
    damaged_to_gt_vertex_map: np.ndarray  # int64 (V_bad,) -> V_gt index
    damaged_boundary_vertex_mask: np.ndarray  # bool (V_bad,) exact boundary loop vertices
    damaged_boundary_ring_vertex_mask: np.ndarray  # bool (V_bad,) within k rings of boundary
    damaged_protected_vertex_mask: np.ndarray  # bool (V_bad,) outside boundary ring
    damaged_protected_face_mask: np.ndarray  # bool (F_bad,) faces with all 3 verts outside boundary
    hole_info: dict[str, Any]


def _select_seed_face(
    vertices: np.ndarray,
    faces: np.ndarray,
    placement_mode: str,
    seed: int,
    sharp_angle_deg: float = 30.0,
) -> int:
    """Choose a deterministic seed face matching the requested geometric feature target."""
    rng = np.random.default_rng(seed)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    centroids = v[f].mean(axis=1)

    if placement_mode == "sharp_edge":
        sharp = dihedral_angles_and_sharp_edges(v, f, sharp_angle_deg=sharp_angle_deg)
        s_edges = sharp["sharp_edges"]
        if s_edges.shape[0] == 0:
            raise ValueError("No sharp edges found for placement_mode='sharp_edge'")
        sharp_verts = set(int(x) for x in s_edges.ravel())
        # Prefer faces touching a sharp edge (and away from 3-way corners if possible)
        sharp_deg: dict[int, int] = {}
        for u, w in s_edges:
            sharp_deg[int(u)] = sharp_deg.get(int(u), 0) + 1
            sharp_deg[int(w)] = sharp_deg.get(int(w), 0) + 1
        interior_sharp_verts = {u for u, d in sharp_deg.items() if d == 2}
        target_verts = interior_sharp_verts if interior_sharp_verts else sharp_verts
        candidates = [
            fi
            for fi in range(f.shape[0])
            if sum(int(x) in target_verts for x in f[fi]) >= 2
        ]
        if not candidates:
            candidates = [
                fi for fi in range(f.shape[0]) if any(int(x) in sharp_verts for x in f[fi])
            ]
        return int(rng.choice(candidates))

    if placement_mode == "chamfer_strip":
        # Chamfer faces have normals at ~45 deg to all coordinate axes (before rotation)
        # In general orientation, chamfer faces are faces whose vertices lie between two sharp creases
        sharp = dihedral_angles_and_sharp_edges(v, f, sharp_angle_deg=sharp_angle_deg)
        s_edges = sharp["sharp_edges"]
        sharp_verts = set(int(x) for x in s_edges.ravel())
        # Pick faces adjacent to sharp edges whose area is smaller than median (bevel strip)
        areas = face_normals_and_areas(v, f)["face_areas"]
        med_area = float(np.median(areas))
        candidates = [
            fi
            for fi in range(f.shape[0])
            if areas[fi] <= 1.05 * med_area
            and any(int(x) in sharp_verts for x in f[fi])
        ]
        if not candidates:
            candidates = list(range(f.shape[0]))
        return int(rng.choice(candidates))

    if placement_mode == "flat_interior":
        # Choose a face on a large flat side far from sharp edges
        sharp = dihedral_angles_and_sharp_edges(v, f, sharp_angle_deg=sharp_angle_deg)
        sharp_verts = np.unique(sharp["sharp_edges"].ravel()) if sharp["sharp_edges"].size else np.zeros(0, dtype=np.int64)
        if sharp_verts.size > 0:
            # Exclude faces within 2 rings of sharp edges
            near_sharp = set(k_ring_vertices(v.shape[0], f, sharp_verts, k=2).tolist())
            candidates = [
                fi for fi in range(f.shape[0]) if not any(int(x) in near_sharp for x in f[fi])
            ]
            if candidates:
                return int(rng.choice(candidates))

    if placement_mode == "curved_side":
        # Avoid flat caps on cylinders (faces touching sharp rim edges)
        sharp = dihedral_angles_and_sharp_edges(v, f, sharp_angle_deg=sharp_angle_deg)
        sharp_verts = np.unique(sharp["sharp_edges"].ravel()) if sharp["sharp_edges"].size else np.zeros(0, dtype=np.int64)
        if sharp_verts.size > 0:
            near_rim = set(k_ring_vertices(v.shape[0], f, sharp_verts, k=2).tolist())
            candidates = [
                fi for fi in range(f.shape[0]) if not any(int(x) in near_rim for x in f[fi])
            ]
            if candidates:
                return int(rng.choice(candidates))

    # Default: uniform over faces
    _ = centroids
    return int(rng.integers(0, f.shape[0]))


def punch_disk_hole(
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    *,
    target_num_faces: int = 16,
    placement_mode: str = "random",
    seed: int = 0,
    boundary_ring_k: int = 2,
    sharp_angle_deg: float = 30.0,
    max_attempts: int = 20,
) -> HoleSample:
    """Punch a verified single-loop topological disk hole while keeping GT and masks.

    Guarantees the resulting damaged mesh has:
    - Exactly 1 connected component
    - Exactly 1 clean simple boundary loop
    - 0 non-manifold edges and 0 non-manifold vertices
    - No isolated unreferenced vertices (compacted with exact vertex map back to GT)
    """
    v_gt = np.asarray(gt_vertices, dtype=np.float64)
    f_gt = np.asarray(gt_faces, dtype=np.int64)
    ff_adj = face_face_adjacency(f_gt)

    for attempt in range(max_attempts):
        cur_seed = seed + attempt * 997
        seed_face = _select_seed_face(
            v_gt, f_gt, placement_mode=placement_mode, seed=cur_seed, sharp_angle_deg=sharp_angle_deg
        )

        # Grow a BFS patch of approximately target_num_faces around seed_face
        removed: set[int] = {seed_face}
        q = deque([seed_face])
        rng = np.random.default_rng(cur_seed + 13)
        while q and len(removed) < target_num_faces:
            curr = q.popleft()
            nbrs = list(ff_adj[curr])
            rng.shuffle(nbrs)
            for nb in nbrs:
                if nb not in removed:
                    removed.add(nb)
                    q.append(nb)
                    if len(removed) >= target_num_faces:
                        break

        missing_mask = np.zeros(f_gt.shape[0], dtype=bool)
        missing_mask[list(removed)] = True
        kept_faces = f_gt[~missing_mask]

        # Compact referenced vertices while maintaining deterministic ascending GT index order
        used_gt_verts = np.unique(kept_faces.ravel())
        gt_to_bad = np.full(v_gt.shape[0], -1, dtype=np.int64)
        gt_to_bad[used_gt_verts] = np.arange(used_gt_verts.shape[0], dtype=np.int64)
        v_bad = v_gt[used_gt_verts].copy()
        f_bad = gt_to_bad[kept_faces]

        # Strict topological verification of the punched hole
        comps = connected_components(v_bad.shape[0], f_bad)
        b_loops = extract_boundary_loops(f_bad)
        nm_e = detect_non_manifold_edges(f_bad)
        nm_v = detect_non_manifold_vertices(v_bad.shape[0], f_bad)

        if (
            comps["num_mesh_components"] == 1
            and b_loops["num_boundary_loops"] == 1
            and not b_loops["has_non_simple_boundary_vertex"]
            and nm_e["num_non_manifold_edges"] == 0
            and nm_v["num_non_manifold_vertices"] == 0
        ):
            b_edges = detect_boundary_edges(f_bad)
            b_verts = np.unique(b_edges.ravel())
            b_mask = np.zeros(v_bad.shape[0], dtype=bool)
            b_mask[b_verts] = True

            ring_verts = k_ring_vertices(v_bad.shape[0], f_bad, b_verts, k=boundary_ring_k)
            ring_mask = np.zeros(v_bad.shape[0], dtype=bool)
            ring_mask[ring_verts] = True

            prot_v_mask = ~ring_mask
            prot_f_mask = ~np.any(b_mask[f_bad], axis=1)

            hole_info = {
                "placement_mode": placement_mode,
                "seed": int(seed),
                "attempt_used": int(attempt),
                "seed_face_gt": int(seed_face),
                "num_removed_faces": int(np.sum(missing_mask)),
                "num_removed_vertices": int(v_gt.shape[0] - v_bad.shape[0]),
                "boundary_loop_length": int(b_loops["loop_lengths"][0]),
                "boundary_ring_k": int(boundary_ring_k),
                "num_boundary_ring_vertices": int(np.sum(ring_mask)),
                "num_protected_vertices": int(np.sum(prot_v_mask)),
            }
            return HoleSample(
                gt_vertices=v_gt,
                gt_faces=f_gt,
                damaged_vertices=v_bad,
                damaged_faces=f_bad,
                gt_missing_face_mask=missing_mask,
                damaged_to_gt_vertex_map=used_gt_verts,
                damaged_boundary_vertex_mask=b_mask,
                damaged_boundary_ring_vertex_mask=ring_mask,
                damaged_protected_vertex_mask=prot_v_mask,
                damaged_protected_face_mask=prot_f_mask,
                hole_info=hole_info,
            )

    raise RuntimeError(
        f"Failed to punch a clean single-loop disk hole after {max_attempts} attempts "
        f"(mode={placement_mode}, target_num_faces={target_num_faces})"
    )
