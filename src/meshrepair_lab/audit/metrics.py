"""Ground-truth comparison, feature preservation, and locality metrics.

Strictly separates geometric accuracy, sharp-edge preservation, and protected-region
modification locality (Review Principles #4 and #5).
"""

from __future__ import annotations

from typing import Any

import igl
import numpy as np
from scipy.spatial import cKDTree

from meshrepair_lab.core.geometry import (
    dihedral_angles_and_sharp_edges,
    face_normals_and_areas,
)


def _sample_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sample points uniformly by area on a triangle mesh.

    Returns (points, unit_normals, face_indices).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    geom = face_normals_and_areas(v, f)
    areas = geom["face_areas"]
    normals = geom["face_normals"]
    total = float(np.sum(areas))
    if f.shape[0] == 0 or total <= 0.0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )

    rng = np.random.default_rng(seed)
    probs = areas / total
    face_ids = rng.choice(f.shape[0], size=num_samples, p=probs)

    # Uniform barycentric sampling: sqrt(r1) trick
    r1 = np.sqrt(rng.random(num_samples))
    r2 = rng.random(num_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    tri = f[face_ids]
    pts = w0[:, None] * v[tri[:, 0]] + w1[:, None] * v[tri[:, 1]] + w2[:, None] * v[tri[:, 2]]
    nrms = normals[face_ids]
    return pts, nrms, face_ids


def _point_to_mesh_distances(
    points: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Euclidean point-to-triangle-mesh distances via libigl AABB tree.

    Returns (distances, closest_face_indices).
    """
    if points.shape[0] == 0 or target_faces.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)

    pts = np.ascontiguousarray(points, dtype=np.float64)
    tv = np.ascontiguousarray(target_vertices, dtype=np.float64)
    tf = np.ascontiguousarray(target_faces, dtype=np.int64)
    sqr_d, face_idx, _ = igl.point_mesh_squared_distance(pts, tv, tf)
    dists = np.sqrt(np.maximum(np.asarray(sqr_d, dtype=np.float64), 0.0))
    return dists, np.asarray(face_idx, dtype=np.int64)


def point_to_surface_metrics(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    *,
    num_samples: int = 20000,
    seed: int = 0,
    gt_eval_face_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute bidirectional Point-to-Surface, Chamfer, and Hausdorff metrics.

    If `gt_eval_face_mask` is provided (e.g., missing GT region only), also computes
    targeted recall metrics from those GT faces to the predicted surface.
    """
    pts_pred, _, _ = _sample_surface_points(pred_vertices, pred_faces, num_samples, seed)
    pts_gt, _, _ = _sample_surface_points(gt_vertices, gt_faces, num_samples, seed + 1)

    d_p2g, _ = _point_to_mesh_distances(pts_pred, gt_vertices, gt_faces)
    d_g2p, _ = _point_to_mesh_distances(pts_gt, pred_vertices, pred_faces)

    p2g_mean = float(np.mean(d_p2g)) if d_p2g.size else float("nan")
    g2p_mean = float(np.mean(d_g2p)) if d_g2p.size else float("nan")
    p2g_max = float(np.max(d_p2g)) if d_p2g.size else float("nan")
    g2p_max = float(np.max(d_g2p)) if d_g2p.size else float("nan")

    out: dict[str, Any] = {
        "pred_to_gt_mean": p2g_mean,
        "pred_to_gt_rms": float(np.sqrt(np.mean(d_p2g**2))) if d_p2g.size else float("nan"),
        "pred_to_gt_p95": float(np.percentile(d_p2g, 95)) if d_p2g.size else float("nan"),
        "pred_to_gt_max": p2g_max,
        "gt_to_pred_mean": g2p_mean,
        "gt_to_pred_rms": float(np.sqrt(np.mean(d_g2p**2))) if d_g2p.size else float("nan"),
        "gt_to_pred_p95": float(np.percentile(d_g2p, 95)) if d_g2p.size else float("nan"),
        "gt_to_pred_max": g2p_max,
        "chamfer_l1": 0.5 * (p2g_mean + g2p_mean),
        "hausdorff": max(p2g_max, g2p_max),
        "num_samples": int(num_samples),
    }

    if gt_eval_face_mask is not None:
        mask = np.asarray(gt_eval_face_mask, dtype=bool)
        sub_gt_faces = np.asarray(gt_faces, dtype=np.int64)[mask]
        if sub_gt_faces.shape[0] > 0:
            pts_sub, _, _ = _sample_surface_points(
                gt_vertices, sub_gt_faces, max(2000, num_samples // 2), seed + 2
            )
            d_sub, _ = _point_to_mesh_distances(pts_sub, pred_vertices, pred_faces)
            out["missing_region_gt_to_pred_mean"] = float(np.mean(d_sub))
            out["missing_region_gt_to_pred_p95"] = float(np.percentile(d_sub, 95))
            out["missing_region_gt_to_pred_max"] = float(np.max(d_sub))

    return out


def normal_consistency_metrics(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    *,
    num_samples: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute oriented and unoriented normal angular error against nearest GT faces."""
    pts_pred, n_pred, _ = _sample_surface_points(pred_vertices, pred_faces, num_samples, seed)
    gt_normals = face_normals_and_areas(gt_vertices, gt_faces)["face_normals"]
    _, closest_gt_f = _point_to_mesh_distances(pts_pred, gt_vertices, gt_faces)

    if closest_gt_f.size == 0:
        return {}

    matched_gt_n = gt_normals[closest_gt_f]
    dots = np.clip(np.sum(n_pred * matched_gt_n, axis=1), -1.0, 1.0)
    ang_oriented = np.degrees(np.arccos(dots))
    ang_unoriented = np.degrees(np.arccos(np.abs(dots)))

    return {
        "normal_cosine_mean": float(np.mean(dots)),
        "normal_abs_cosine_mean": float(np.mean(np.abs(dots))),
        "normal_angle_oriented_mean_deg": float(np.mean(ang_oriented)),
        "normal_angle_oriented_p95_deg": float(np.percentile(ang_oriented, 95)),
        "normal_angle_unoriented_mean_deg": float(np.mean(ang_unoriented)),
        "normal_angle_unoriented_p95_deg": float(np.percentile(ang_unoriented, 95)),
    }


def _sample_edge_points(
    vertices: np.ndarray,
    edges: np.ndarray,
    points_per_unit: float = 100.0,
    min_per_edge: int = 5,
) -> np.ndarray:
    """Uniformly sample points along a set of line segments."""
    if edges.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64)
    chunks: list[np.ndarray] = []
    for u, w in edges:
        p0, p1 = v[int(u)], v[int(w)]
        length = float(np.linalg.norm(p1 - p0))
        k = max(min_per_edge, int(np.ceil(length * points_per_unit)))
        ts = np.linspace(0.0, 1.0, k)[:, None]
        chunks.append((1.0 - ts) * p0 + ts * p1)
    return np.vstack(chunks)


def sharp_edge_preservation_metrics(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    *,
    sharp_angle_deg: float = 30.0,
) -> dict[str, Any]:
    """Compare sharp-edge curves between predicted and GT meshes."""
    gt_sharp = dihedral_angles_and_sharp_edges(gt_vertices, gt_faces, sharp_angle_deg)
    pr_sharp = dihedral_angles_and_sharp_edges(pred_vertices, pred_faces, sharp_angle_deg)

    gt_edges = gt_sharp["sharp_edges"]
    pr_edges = pr_sharp["sharp_edges"]

    out: dict[str, Any] = {
        "sharp_angle_threshold_deg": float(sharp_angle_deg),
        "gt_num_sharp_edges": int(gt_edges.shape[0]),
        "pred_num_sharp_edges": int(pr_edges.shape[0]),
    }

    if gt_edges.shape[0] == 0 and pr_edges.shape[0] == 0:
        out["sharp_edge_chamfer"] = 0.0
        out["sharp_edge_hausdorff"] = 0.0
        return out

    if gt_edges.shape[0] == 0 or pr_edges.shape[0] == 0:
        out["sharp_edge_chamfer"] = float("inf")
        out["sharp_edge_hausdorff"] = float("inf")
        return out

    pts_gt = _sample_edge_points(gt_vertices, gt_edges)
    pts_pr = _sample_edge_points(pred_vertices, pr_edges)

    d_g2p, _ = cKDTree(pts_pr).query(pts_gt)
    d_p2g, _ = cKDTree(pts_gt).query(pts_pr)

    out["sharp_gt_to_pred_mean"] = float(np.mean(d_g2p))
    out["sharp_gt_to_pred_max"] = float(np.max(d_g2p))
    out["sharp_pred_to_gt_mean"] = float(np.mean(d_p2g))
    out["sharp_pred_to_gt_max"] = float(np.max(d_p2g))
    out["sharp_edge_chamfer"] = 0.5 * (float(np.mean(d_g2p)) + float(np.mean(d_p2g)))
    out["sharp_edge_hausdorff"] = max(float(np.max(d_g2p)), float(np.max(d_p2g)))
    return out


def locality_preservation_metrics(
    orig_vertices: np.ndarray,
    orig_faces: np.ndarray,
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    *,
    protected_vertex_mask: np.ndarray | None = None,
    protected_face_mask: np.ndarray | None = None,
    num_samples: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure unintended modifications in protected (unedited) regions.

    Checks both exact vertex/face identity (when indexing is preserved) and
    representation-independent point-to-surface drift on protected faces.
    """
    ov = np.asarray(orig_vertices, dtype=np.float64)
    of = np.asarray(orig_faces, dtype=np.int64)
    pv = np.asarray(pred_vertices, dtype=np.float64)
    pf = np.asarray(pred_faces, dtype=np.int64)

    out: dict[str, Any] = {}

    if protected_vertex_mask is not None:
        vmask = np.asarray(protected_vertex_mask, dtype=bool)
        if pv.shape[0] >= ov.shape[0]:
            disp = np.linalg.norm(pv[: ov.shape[0]][vmask] - ov[vmask], axis=1)
            out["protected_vertex_disp_max"] = float(np.max(disp)) if disp.size else 0.0
            out["protected_vertex_disp_mean"] = float(np.mean(disp)) if disp.size else 0.0
            out["protected_vertex_exact_match"] = bool(
                out["protected_vertex_disp_max"] <= 1e-12
            )
        else:
            out["protected_vertex_exact_match"] = False

    if protected_face_mask is not None:
        fmask = np.asarray(protected_face_mask, dtype=bool)
        prot_faces = of[fmask]
        if prot_faces.shape[0] > 0:
            pts_prot, _, _ = _sample_surface_points(ov, prot_faces, num_samples, seed)
            d_drift, _ = _point_to_mesh_distances(pts_prot, pv, pf)
            out["protected_surface_drift_mean"] = float(np.mean(d_drift))
            out["protected_surface_drift_max"] = float(np.max(d_drift))
            # Check exact combinatorial preservation of protected faces as a set
            orig_set = {tuple(sorted((int(a), int(b), int(c)))) for a, b, c in prot_faces}
            pred_set = {tuple(sorted((int(a), int(b), int(c)))) for a, b, c in pf}
            preserved = len(orig_set & pred_set)
            out["protected_face_connectivity_preserved_ratio"] = preserved / len(orig_set)

    return out


def evaluate_repair_against_gt(
    orig_damaged_v: np.ndarray,
    orig_damaged_f: np.ndarray,
    repaired_v: np.ndarray,
    repaired_f: np.ndarray,
    gt_v: np.ndarray,
    gt_f: np.ndarray,
    *,
    protected_vertex_mask: np.ndarray | None = None,
    protected_face_mask: np.ndarray | None = None,
    gt_missing_face_mask: np.ndarray | None = None,
    sharp_angle_deg: float = 30.0,
    num_samples: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run full multi-dimensional comparison against GT and protected original region."""
    return {
        "geometric_accuracy": point_to_surface_metrics(
            repaired_v,
            repaired_f,
            gt_v,
            gt_f,
            num_samples=num_samples,
            seed=seed,
            gt_eval_face_mask=gt_missing_face_mask,
        ),
        "normal_consistency": normal_consistency_metrics(
            repaired_v,
            repaired_f,
            gt_v,
            gt_f,
            num_samples=num_samples,
            seed=seed,
        ),
        "feature_preservation": sharp_edge_preservation_metrics(
            repaired_v,
            repaired_f,
            gt_v,
            gt_f,
            sharp_angle_deg=sharp_angle_deg,
        ),
        "modification_locality": locality_preservation_metrics(
            orig_damaged_v,
            orig_damaged_f,
            repaired_v,
            repaired_f,
            protected_vertex_mask=protected_vertex_mask,
            protected_face_mask=protected_face_mask,
            seed=seed,
        ),
    }
