"""Hand-implemented discrete differential geometry & mesh quality primitives.

Pure NumPy + SciPy implementations designed to be cross-validated against
libigl / trimesh in automated tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .topology import undirected_edge_incidence


def face_normals_and_areas(
    vertices: np.ndarray,
    faces: np.ndarray,
    area_eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute unnormalized cross products, areas, unit face normals, and degenerate faces."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    m = f.shape[0]
    if m == 0:
        return {
            "face_normals": np.zeros((0, 3), dtype=np.float64),
            "face_areas": np.zeros(0, dtype=np.float64),
            "double_areas": np.zeros(0, dtype=np.float64),
            "degenerate_face_indices": np.zeros(0, dtype=np.int64),
            "num_degenerate_faces": 0,
            "total_area": 0.0,
        }

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    double_areas = np.linalg.norm(cross, axis=1)
    areas = 0.5 * double_areas

    repeated_vert = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    degenerate_mask = repeated_vert | (areas <= area_eps) | ~np.isfinite(areas)

    normals = np.zeros_like(cross)
    valid = double_areas > 0.0
    normals[valid] = cross[valid] / double_areas[valid, None]

    deg_indices = np.flatnonzero(degenerate_mask)
    return {
        "face_normals": normals,
        "face_areas": areas,
        "double_areas": double_areas,
        "degenerate_face_indices": deg_indices,
        "num_degenerate_faces": int(deg_indices.shape[0]),
        "total_area": float(np.sum(areas)),
    }


def vertex_normals_area_weighted(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    vnorm = np.zeros_like(v, dtype=np.float64)
    if f.shape[0] == 0:
        return vnorm

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    # Cross product magnitude is 2 * area, so summing cross directly is area-weighted
    cross = np.cross(v1 - v0, v2 - v0)
    np.add.at(vnorm, f[:, 0], cross)
    np.add.at(vnorm, f[:, 1], cross)
    np.add.at(vnorm, f[:, 2], cross)

    lens = np.linalg.norm(vnorm, axis=1)
    valid = lens > 1e-15
    vnorm[valid] /= lens[valid, None]
    return vnorm


def triangle_quality_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    min_angle_threshold_deg: float = 15.0,
) -> dict[str, Any]:
    """Compute per-triangle interior angles, aspect ratios, and edge-length distributions.

    Aspect ratio definition (normalized so equilateral triangle == 1.0):
        AR = R / (2 * r) = (a * b * c) / (8 * (s - a) * (s - b) * (s - c))
    where R is circumradius, r is inradius, a,b,c are side lengths, s = (a+b+c)/2.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if f.shape[0] == 0:
        return {
            "min_angles_deg": np.zeros(0, dtype=np.float64),
            "max_angles_deg": np.zeros(0, dtype=np.float64),
            "aspect_ratios": np.zeros(0, dtype=np.float64),
            "edge_lengths": np.zeros(0, dtype=np.float64),
            "summary": {},
        }

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]

    e0 = v2 - v1  # opposite v0
    e1 = v0 - v2  # opposite v1
    e2 = v1 - v0  # opposite v2

    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)

    # Interior angles via dot products of outgoing edge vectors
    def _angle_deg(u: np.ndarray, w: np.ndarray) -> np.ndarray:
        nu = np.linalg.norm(u, axis=1)
        nw = np.linalg.norm(w, axis=1)
        denom = nu * nw
        cos_val = np.zeros(u.shape[0], dtype=np.float64)
        valid = denom > 1e-15
        cos_val[valid] = np.sum(u[valid] * w[valid], axis=1) / denom[valid]
        cos_val = np.clip(cos_val, -1.0, 1.0)
        angles = np.degrees(np.arccos(cos_val))
        angles[~valid] = 0.0
        return angles

    a0 = _angle_deg(v1 - v0, v2 - v0)
    a1 = _angle_deg(v2 - v1, v0 - v1)
    a2 = _angle_deg(v0 - v2, v1 - v2)

    all_angles = np.stack([a0, a1, a2], axis=1)
    min_angles = np.min(all_angles, axis=1)
    max_angles = np.max(all_angles, axis=1)

    s = 0.5 * (l0 + l1 + l2)
    denom = 8.0 * np.maximum(s - l0, 0.0) * np.maximum(s - l1, 0.0) * np.maximum(s - l2, 0.0)
    aspect_ratios = np.full(f.shape[0], np.inf, dtype=np.float64)
    good = denom > 1e-18
    aspect_ratios[good] = (l0[good] * l1[good] * l2[good]) / denom[good]

    edge_lengths = np.concatenate([l0, l1, l2])
    finite_ar = aspect_ratios[np.isfinite(aspect_ratios)]

    summary = {
        "min_angle_deg_min": float(np.min(min_angles)),
        "min_angle_deg_p05": float(np.percentile(min_angles, 5)),
        "min_angle_deg_median": float(np.median(min_angles)),
        "min_angle_deg_mean": float(np.mean(min_angles)),
        "max_angle_deg_max": float(np.max(max_angles)),
        "fraction_below_angle_threshold": float(np.mean(min_angles < min_angle_threshold_deg)),
        "angle_threshold_deg": float(min_angle_threshold_deg),
        "aspect_ratio_median": float(np.median(finite_ar)) if finite_ar.size else float("inf"),
        "aspect_ratio_p95": float(np.percentile(finite_ar, 95)) if finite_ar.size else float("inf"),
        "aspect_ratio_max": float(np.max(finite_ar)) if finite_ar.size else float("inf"),
        "num_infinite_aspect_ratio": int(np.sum(~np.isfinite(aspect_ratios))),
        "edge_length_min": float(np.min(edge_lengths)),
        "edge_length_median": float(np.median(edge_lengths)),
        "edge_length_mean": float(np.mean(edge_lengths)),
        "edge_length_max": float(np.max(edge_lengths)),
    }

    return {
        "min_angles_deg": min_angles,
        "max_angles_deg": max_angles,
        "aspect_ratios": aspect_ratios,
        "edge_lengths": edge_lengths,
        "summary": summary,
    }


def dihedral_angles_and_sharp_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
    sharp_angle_deg: float = 30.0,
) -> dict[str, Any]:
    """Compute unsigned dihedral angles (degrees) on interior manifold edges and extract sharp edges."""
    geom = face_normals_and_areas(vertices, faces)
    normals = geom["face_normals"]
    incidence = undirected_edge_incidence(faces)

    interior_edges: list[tuple[int, int]] = []
    angles_deg: list[float] = []
    sharp_edges: list[tuple[int, int]] = []

    for edge_key, inc in incidence.items():
        if len(inc) != 2:
            continue
        f0, f1 = inc[0][0], inc[1][0]
        n0, n1 = normals[f0], normals[f1]
        if np.linalg.norm(n0) < 0.5 or np.linalg.norm(n1) < 0.5:
            continue
        dot = float(np.clip(np.dot(n0, n1), -1.0, 1.0))
        ang = float(np.degrees(np.arccos(dot)))
        interior_edges.append(edge_key)
        angles_deg.append(ang)
        if ang >= sharp_angle_deg:
            sharp_edges.append(edge_key)

    angles_arr = np.asarray(angles_deg, dtype=np.float64)
    return {
        "interior_edges": np.asarray(interior_edges, dtype=np.int64).reshape(-1, 2),
        "dihedral_angles_deg": angles_arr,
        "sharp_edges": np.asarray(sharp_edges, dtype=np.int64).reshape(-1, 2),
        "num_sharp_edges": len(sharp_edges),
        "sharp_angle_threshold_deg": float(sharp_angle_deg),
        "max_dihedral_deg": float(np.max(angles_arr)) if angles_arr.size else 0.0,
        "mean_dihedral_deg": float(np.mean(angles_arr)) if angles_arr.size else 0.0,
    }


def uniform_laplacian(num_vertices: int, faces: np.ndarray) -> sparse.csr_matrix:
    """Build the symmetric uniform graph Laplacian L (off-diag = +1, diag = -deg(i)).

    Sign convention matches libigl (`igl.cotmatrix`): negative semi-definite,
    so `(L @ X)[i] = sum_{j in N(i)} (X[j] - X[i])`.
    """
    f = np.asarray(faces, dtype=np.int64)
    if f.shape[0] == 0:
        return sparse.csr_matrix((num_vertices, num_vertices), dtype=np.float64)

    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 1], f[:, 2], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0], f[:, 2]])
    mask = rows != cols
    adj = sparse.coo_matrix(
        (np.ones(np.sum(mask), dtype=np.float64), (rows[mask], cols[mask])),
        shape=(num_vertices, num_vertices),
    ).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    return (adj - sparse.diags(deg, format="csr")).tocsr()


def cotangent_laplacian(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[sparse.csr_matrix, sparse.dia_matrix]:
    """Build the cotangent Laplacian stiffness matrix L and barycentric mass matrix M.

    Convention matches `igl.cotmatrix(V, F)`:
    - L is symmetric negative semi-definite:
        L[i, j] = 0.5 * (cot(alpha_ij) + cot(beta_ij))  for i != j
        L[i, i] = -sum_{j != i} L[i, j]
    - M is diagonal barycentric mass matrix: M[i, i] = (1/3) * sum_{f incident i} Area(f).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n = v.shape[0]
    if f.shape[0] == 0:
        return (
            sparse.csr_matrix((n, n), dtype=np.float64),
            sparse.diags(np.zeros(n, dtype=np.float64), format="dia"),
        )

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]

    # Half-cotangent at each corner: 0.5 * (u . w) / ||u x w||
    def _half_cot(u: np.ndarray, w: np.ndarray) -> np.ndarray:
        cross_norm = np.linalg.norm(np.cross(u, w), axis=1)
        dot = np.sum(u * w, axis=1)
        out = np.zeros_like(dot)
        valid = cross_norm > 1e-15
        out[valid] = 0.5 * dot[valid] / cross_norm[valid]
        return out

    # Corner 0 is opposite edge (1, 2), corner 1 opposite (2, 0), corner 2 opposite (0, 1)
    c0 = _half_cot(v1 - v0, v2 - v0)
    c1 = _half_cot(v2 - v1, v0 - v1)
    c2 = _half_cot(v0 - v2, v1 - v2)

    i = np.concatenate([f[:, 1], f[:, 2], f[:, 2], f[:, 0], f[:, 0], f[:, 1]])
    j = np.concatenate([f[:, 2], f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0]])
    w = np.concatenate([c0, c0, c1, c1, c2, c2])

    off = sparse.coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    off.sum_duplicates()
    diag = np.asarray(off.sum(axis=1)).ravel()
    L = (off - sparse.diags(diag, format="csr")).tocsr()

    # Barycentric mass matrix
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    mass = np.zeros(n, dtype=np.float64)
    np.add.at(mass, f[:, 0], areas / 3.0)
    np.add.at(mass, f[:, 1], areas / 3.0)
    np.add.at(mass, f[:, 2], areas / 3.0)
    M = sparse.diags(mass, format="dia")
    return L, M


def detect_coincident_vertices(
    vertices: np.ndarray,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Identify spatially coincident vertex pairs within tolerance (diagnostic only!).

    Does NOT weld vertices: coincident vertices may legitimately exist at UV/normal seams.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.shape[0] < 2:
        return {"num_coincident_pairs": 0, "num_vertices_with_coincident_partner": 0}

    tree = cKDTree(v)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    if pairs.size == 0:
        return {"num_coincident_pairs": 0, "num_vertices_with_coincident_partner": 0}

    verts = np.unique(pairs.ravel())
    return {
        "num_coincident_pairs": int(pairs.shape[0]),
        "num_vertices_with_coincident_partner": int(verts.shape[0]),
        "tolerance": float(tol),
    }


def _segment_intersects_triangle_strict(
    p0: np.ndarray,
    p1: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    eps: float = 1e-10,
) -> bool:
    """Double-precision Moller-Trumbore segment [p0, p1] vs triangle (t0, t1, t2) test."""
    d = p1 - p0
    e1 = t1 - t0
    e2 = t2 - t0
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) < eps:
        return False
    f = 1.0 / a
    s = p0 - t0
    u = f * float(np.dot(s, h))
    if u < -eps or u > 1.0 + eps:
        return False
    q = np.cross(s, e1)
    v = f * float(np.dot(d, q))
    if v < -eps or u + v > 1.0 + eps:
        return False
    t = f * float(np.dot(e2, q))
    return eps < t < 1.0 - eps


def _triangles_2d_strict_overlap(tri1: np.ndarray, tri2: np.ndarray, eps: float = 1e-10) -> bool:
    """Exact 2D Separating Axis Theorem (SAT) check for strict interior overlap of two 2D triangles."""
    for poly in (tri1, tri2):
        for k in range(3):
            edge = poly[(k + 1) % 3] - poly[k]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = float(np.hypot(axis[0], axis[1]))
            if norm < 1e-15:
                continue
            axis /= norm
            p1 = tri1 @ axis
            p2 = tri2 @ axis
            # Strictly separated or touching only at boundary edge/vertex
            if float(np.max(p1)) <= float(np.min(p2)) + eps:
                return False
            if float(np.max(p2)) <= float(np.min(p1)) + eps:
                return False
    return True


def _pair_self_intersects(
    v: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    eps: float = 1e-9,
) -> bool:
    """Test whether two non-degenerate triangles strictly intersect in double precision."""
    s1 = (int(f1[0]), int(f1[1]), int(f1[2]))
    s2 = (int(f2[0]), int(f2[1]), int(f2[2]))
    shared = [x for x in s1 if x in s2]
    n_shared = len(shared)

    if n_shared == 3:
        return True

    if n_shared == 2:
        # Adjacent triangles sharing an edge only self-intersect if folded 180 deg onto each other
        u, w = shared[0], shared[1]
        p = [x for x in s1 if x not in shared][0]
        q = [x for x in s2 if x not in shared][0]
        edge = v[w] - v[u]
        e_len = float(np.linalg.norm(edge))
        if e_len < 1e-15:
            return False
        # Check coplanarity via normals and verify p, q lie on the SAME side of edge (u, w)
        if abs(float(np.dot(n1, n2))) > 1.0 - 1e-7:
            c1 = np.cross(edge, v[p] - v[u])
            c2 = np.cross(edge, v[q] - v[u])
            if float(np.dot(c1, c2)) > eps * (e_len**2):
                return True
        return False

    t1 = v[f1]
    t2 = v[f2]

    if n_shared == 1:
        u = shared[0]
        a1, b1 = [x for x in s1 if x != u]
        a2, b2 = [x for x in s2 if x != u]
        # Opposite edge of one triangle piercing the other
        if _segment_intersects_triangle_strict(v[a1], v[b1], t2[0], t2[1], t2[2], eps=eps):
            return True
        if _segment_intersects_triangle_strict(v[a2], v[b2], t1[0], t1[1], t1[2], eps=eps):
            return True
        # Coplanar case: check strict 2D interior overlap (safe under arbitrary 3D rotation!)
        d_a2 = abs(float(np.dot(v[a2] - v[u], n1)))
        d_b2 = abs(float(np.dot(v[b2] - v[u], n1)))
        if max(d_a2, d_b2) < eps:
            drop_axis = int(np.argmax(np.abs(n1)))
            keep = [ax for ax in range(3) if ax != drop_axis]
            return _triangles_2d_strict_overlap(t1[:, keep], t2[:, keep], eps=eps)
        return False

    # n_shared == 0: plane separation broad check
    d2 = (t2 - t1[0]) @ n1
    if float(np.min(d2)) > eps or float(np.max(d2)) < -eps:
        return False
    d1 = (t1 - t2[0]) @ n2
    if float(np.min(d1)) > eps or float(np.max(d1)) < -eps:
        return False

    # Coplanar disjoint triangles
    if float(np.max(np.abs(d2))) < eps and float(np.max(np.abs(d1))) < eps:
        drop_axis = int(np.argmax(np.abs(n1)))
        keep = [ax for ax in range(3) if ax != drop_axis]
        return _triangles_2d_strict_overlap(t1[:, keep], t2[:, keep], eps=eps)

    # Non-coplanar disjoint triangles: test all 6 edges against the opposite triangle
    for k in range(3):
        if _segment_intersects_triangle_strict(
            t1[k], t1[(k + 1) % 3], t2[0], t2[1], t2[2], eps=eps
        ):
            return True
        if _segment_intersects_triangle_strict(
            t2[k], t2[(k + 1) % 3], t1[0], t1[1], t1[2], eps=eps
        ):
            return True
    return False


def detect_self_intersections(
    vertices: np.ndarray,
    faces: np.ndarray,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """Double-precision AABB sweep-and-prune triangle self-intersection detector.

    Rotation-invariant and immune to the float32 coplanar false positives seen in
    VCG/MeshLab on rotated subdivided planar meshes.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    m = f.shape[0]
    if m < 2:
        return {
            "checked": True,
            "backend": "exact_aabb_float64",
            "num_self_intersecting_faces": 0,
            "self_intersecting_face_indices": [],
            "num_intersecting_pairs": 0,
        }

    geom = face_normals_and_areas(v, f)
    normals = geom["face_normals"]
    valid = geom["face_areas"] > 1e-14

    tris = v[f]  # (M, 3, 3)
    aabb_min = np.min(tris, axis=1)
    aabb_max = np.max(tris, axis=1)

    # Sweep-and-prune along X axis
    order = np.argsort(aabb_min[:, 0], kind="mergesort")
    min_x = aabb_min[order, 0]
    max_x = aabb_max[order, 0]
    min_y = aabb_min[order, 1]
    max_y = aabb_max[order, 1]
    min_z = aabb_min[order, 2]
    max_z = aabb_max[order, 2]

    flagged: set[int] = set()
    num_pairs = 0

    for pos_i in range(m):
        fi = int(order[pos_i])
        if not valid[fi]:
            continue
        hi = int(np.searchsorted(min_x, max_x[pos_i] + eps, side="right"))
        if hi <= pos_i + 1:
            continue
        sl = slice(pos_i + 1, hi)
        yz_overlap = (
            (min_y[sl] <= max_y[pos_i] + eps)
            & (max_y[sl] >= min_y[pos_i] - eps)
            & (min_z[sl] <= max_z[pos_i] + eps)
            & (max_z[sl] >= min_z[pos_i] - eps)
        )
        cand_offsets = np.flatnonzero(yz_overlap)
        for off in cand_offsets:
            fj = int(order[pos_i + 1 + int(off)])
            if not valid[fj]:
                continue
            if _pair_self_intersects(v, f[fi], f[fj], normals[fi], normals[fj], eps=eps):
                flagged.add(fi)
                flagged.add(fj)
                num_pairs += 1

    indices = sorted(flagged)
    return {
        "checked": True,
        "backend": "exact_aabb_float64",
        "num_self_intersecting_faces": len(indices),
        "self_intersecting_face_indices": indices,
        "num_intersecting_pairs": num_pairs,
    }
