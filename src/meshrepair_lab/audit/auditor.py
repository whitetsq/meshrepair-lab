"""Strictly read-only Mesh Audit and Diagnosis module.

Design principle (Review Principle #2):
- Audit NEVER mutates the input mesh (enforced via SHA-256 pre/post fingerprint checks).
- Audit reports factual topological, geometric, feature, and quality measurements.
- Diagnosis classifies findings into hard defects vs. ambiguous structural warnings
  (e.g., coincident vertices might be UV seams; open boundaries might be intentional shells).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from meshrepair_lab.core.geometry import (
    detect_coincident_vertices,
    detect_self_intersections,
    dihedral_angles_and_sharp_edges,
    face_normals_and_areas,
    triangle_quality_metrics,
)
from meshrepair_lab.core.io import mesh_fingerprint
from meshrepair_lab.core.topology import (
    connected_components,
    detect_duplicate_faces,
    detect_non_manifold_edges,
    detect_non_manifold_vertices,
    euler_characteristic,
    extract_boundary_loops,
)


def _detect_self_intersections_pymeshlab(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> dict[str, Any]:
    """Run exact triangle-triangle self-intersection detection via PyMeshLab on a copy."""
    if faces.shape[0] < 2:
        return {
            "checked": True,
            "backend": "pymeshlab",
            "num_self_intersecting_faces": 0,
            "self_intersecting_face_indices": [],
        }

    try:
        import pymeshlab

        ms = pymeshlab.MeshSet()
        m = pymeshlab.Mesh(
            vertex_matrix=np.array(vertices, dtype=np.float64, copy=True),
            face_matrix=np.array(faces, dtype=np.int32, copy=True),
        )
        ms.add_mesh(m, "audit_copy")
        ms.compute_selection_by_self_intersections_per_face()
        sel = ms.current_mesh().face_selection_array()
        indices = np.flatnonzero(sel).tolist()
        return {
            "checked": True,
            "backend": "pymeshlab",
            "num_self_intersecting_faces": len(indices),
            "self_intersecting_face_indices": indices,
        }
    except Exception as exc:
        return {
            "checked": False,
            "backend": "pymeshlab",
            "error": str(exc),
            "num_self_intersecting_faces": None,
            "self_intersecting_face_indices": [],
        }


@dataclass
class AuditReport:
    """Structured read-only audit & diagnosis result across independent dimensions."""

    fingerprint: str
    topology: dict[str, Any]
    geometry_validity: dict[str, Any]
    features: dict[str, Any]
    mesh_quality: dict[str, Any]
    diagnosis: dict[str, Any]
    compute_cost: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "topology": self.topology,
            "geometry_validity": self.geometry_validity,
            "features": self.features,
            "mesh_quality": self.mesh_quality,
            "diagnosis": self.diagnosis,
            "compute_cost": self.compute_cost,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


def audit_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    expected_closed: bool = True,
    check_self_intersections: bool = True,
    self_intersection_backend: str = "exact_aabb_float64",
    sharp_angle_deg: float = 30.0,
    min_angle_threshold_deg: float = 15.0,
    area_eps: float = 1e-12,
    coincident_tol: float = 1e-7,
) -> AuditReport:
    """Run a strictly read-only audit and diagnosis on raw triangle mesh (V, F)."""
    t0 = time.perf_counter()
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    fp_before = mesh_fingerprint(v, f)

    # 1. Topological validity (hand-implemented)
    n_verts = v.shape[0]
    euler = euler_characteristic(n_verts, f)
    nm_edges = detect_non_manifold_edges(f)
    nm_verts = detect_non_manifold_vertices(n_verts, f)
    dup_faces = detect_duplicate_faces(f)
    b_loops = extract_boundary_loops(f)
    comps = connected_components(n_verts, f)

    topology = {
        "num_vertices_total": euler["num_vertices_total"],
        "num_vertices_referenced": euler["num_vertices_referenced"],
        "num_isolated_vertices": comps["num_isolated_vertices"],
        "num_edges": euler["num_edges"],
        "num_faces": euler["num_faces"],
        "num_mesh_components": comps["num_mesh_components"],
        "component_face_counts": comps["component_face_counts"],
        "euler_characteristic": euler["euler_characteristic"],
        "genus": euler["genus"],
        "num_non_manifold_edges": nm_edges["num_non_manifold_edges"],
        "num_inconsistent_orientation_edges": nm_edges["num_inconsistent_orientation_edges"],
        "num_non_manifold_vertices": nm_verts["num_non_manifold_vertices"],
        "num_duplicate_face_groups": dup_faces["num_duplicate_groups"],
        "num_extra_duplicate_faces": dup_faces["num_extra_duplicate_faces"],
        "num_boundary_edges": b_loops["num_boundary_edges"],
        "num_boundary_loops": b_loops["num_boundary_loops"],
        "boundary_loop_lengths": b_loops.get("loop_lengths", []),
        "has_non_simple_boundary_vertex": b_loops["has_non_simple_boundary_vertex"],
        "is_watertight_manifold": bool(euler["is_closed_orientable_manifold"]),
    }

    # 2. Geometric validity
    geom = face_normals_and_areas(v, f, area_eps=area_eps)
    coinc = detect_coincident_vertices(v, tol=coincident_tol)
    if check_self_intersections:
        if self_intersection_backend == "pymeshlab":
            si = _detect_self_intersections_pymeshlab(v, f)
        else:
            si = detect_self_intersections(v, f)
    else:
        si = {
            "checked": False,
            "backend": "skipped",
            "num_self_intersecting_faces": None,
            "self_intersecting_face_indices": [],
        }

    bbox_min = v.min(axis=0).tolist() if n_verts > 0 else [0.0, 0.0, 0.0]
    bbox_max = v.max(axis=0).tolist() if n_verts > 0 else [0.0, 0.0, 0.0]
    bbox_diag = float(np.linalg.norm(np.array(bbox_max) - np.array(bbox_min))) if n_verts > 0 else 0.0

    geometry_validity = {
        "total_surface_area": geom["total_area"],
        "num_degenerate_faces": geom["num_degenerate_faces"],
        "num_self_intersecting_faces": si["num_self_intersecting_faces"],
        "self_intersection_checked": si["checked"],
        "self_intersection_backend": si["backend"],
        "num_coincident_vertex_pairs": coinc["num_coincident_pairs"],
        "num_vertices_with_coincident_partner": coinc["num_vertices_with_coincident_partner"],
        "coincident_tolerance": float(coincident_tol),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "bbox_diagonal": bbox_diag,
    }

    # 3. Feature summary (dihedral angles & sharp edges)
    sharp = dihedral_angles_and_sharp_edges(v, f, sharp_angle_deg=sharp_angle_deg)
    features = {
        "num_interior_manifold_edges": int(sharp["interior_edges"].shape[0]),
        "num_sharp_edges": sharp["num_sharp_edges"],
        "sharp_angle_threshold_deg": sharp["sharp_angle_threshold_deg"],
        "max_dihedral_deg": sharp["max_dihedral_deg"],
        "mean_dihedral_deg": sharp["mean_dihedral_deg"],
    }

    # 4. Mesh quality
    qual = triangle_quality_metrics(v, f, min_angle_threshold_deg=min_angle_threshold_deg)
    mesh_quality = qual["summary"]

    # 5. Diagnosis (strictly separates hard defects from ambiguous structural findings)
    hard_defects: list[str] = []
    ambiguous_warnings: list[str] = []

    if topology["num_non_manifold_edges"] > 0:
        hard_defects.append(f"non_manifold_edges ({topology['num_non_manifold_edges']})")
    if topology["num_non_manifold_vertices"] > 0:
        hard_defects.append(f"non_manifold_vertices ({topology['num_non_manifold_vertices']})")
    if topology["num_inconsistent_orientation_edges"] > 0:
        hard_defects.append(
            f"inconsistent_orientation_edges ({topology['num_inconsistent_orientation_edges']})"
        )
    if topology["num_extra_duplicate_faces"] > 0:
        hard_defects.append(f"duplicate_faces ({topology['num_extra_duplicate_faces']})")
    if geometry_validity["num_degenerate_faces"] > 0:
        hard_defects.append(f"degenerate_faces ({geometry_validity['num_degenerate_faces']})")
    if (
        geometry_validity["num_self_intersecting_faces"] is not None
        and geometry_validity["num_self_intersecting_faces"] > 0
    ):
        hard_defects.append(
            f"self_intersections ({geometry_validity['num_self_intersecting_faces']} faces)"
        )

    if topology["num_boundary_loops"] > 0:
        if expected_closed:
            hard_defects.append(
                f"open_boundary_loops ({topology['num_boundary_loops']} loops, "
                f"{topology['num_boundary_edges']} edges)"
            )
        else:
            ambiguous_warnings.append(
                f"open_boundary_present ({topology['num_boundary_loops']} loops; allowed because expected_closed=False)"
            )

    if geometry_validity["num_coincident_vertex_pairs"] > 0:
        ambiguous_warnings.append(
            f"coincident_vertices ({geometry_validity['num_coincident_vertex_pairs']} pairs; "
            "may be intentional UV/normal seams - do not auto-weld without inspection)"
        )
    if topology["num_mesh_components"] > 1:
        ambiguous_warnings.append(
            f"multiple_components ({topology['num_mesh_components']}; "
            "may be intentional separate parts or stray fragments)"
        )
    if topology["num_isolated_vertices"] > 0:
        ambiguous_warnings.append(
            f"isolated_unreferenced_vertices ({topology['num_isolated_vertices']})"
        )

    diagnosis = {
        "expected_closed": bool(expected_closed),
        "is_topologically_valid": bool(
            topology["num_non_manifold_edges"] == 0
            and topology["num_non_manifold_vertices"] == 0
            and topology["num_inconsistent_orientation_edges"] == 0
            and topology["num_extra_duplicate_faces"] == 0
            and (not expected_closed or topology["num_boundary_loops"] == 0)
        ),
        "is_geometrically_valid": bool(
            geometry_validity["num_degenerate_faces"] == 0
            and (
                geometry_validity["num_self_intersecting_faces"] in (0, None)
            )
        ),
        "needs_repair": len(hard_defects) > 0,
        "hard_defects": hard_defects,
        "ambiguous_warnings": ambiguous_warnings,
    }

    # Cryptographic guarantee: Audit never mutated inputs
    fp_after = mesh_fingerprint(v, f)
    if fp_before != fp_after:
        raise RuntimeError("Audit invariant violated: input arrays were mutated!")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    compute_cost = {"audit_wall_time_ms": round(elapsed_ms, 3)}

    return AuditReport(
        fingerprint=fp_before,
        topology=topology,
        geometry_validity=geometry_validity,
        features=features,
        mesh_quality=mesh_quality,
        diagnosis=diagnosis,
        compute_cost=compute_cost,
    )


def format_audit_markdown(report: AuditReport, title: str = "Mesh Audit Report") -> str:
    """Format an AuditReport as a readable Markdown summary."""
    t = report.topology
    g = report.geometry_validity
    fe = report.features
    q = report.mesh_quality
    d = report.diagnosis

    si_str = (
        str(g["num_self_intersecting_faces"])
        if g["self_intersection_checked"]
        else "not checked"
    )

    lines = [
        f"## {title}",
        f"- **SHA-256 Fingerprint**: `{report.fingerprint[:16]}...` (read-only verified)",
        f"- **Audit Time**: `{report.compute_cost['audit_wall_time_ms']:.2f} ms`",
        f"- **Diagnosis**: `needs_repair={d['needs_repair']}` | "
        f"`topologically_valid={d['is_topologically_valid']}` | "
        f"`geometrically_valid={d['is_geometrically_valid']}`",
        "",
        "| Dimension | Key Metrics |",
        "| --- | --- |",
        f"| **Topology** | V={t['num_vertices_total']} (used {t['num_vertices_referenced']}), E={t['num_edges']}, F={t['num_faces']}, "
        f"chi={t['euler_characteristic']}, genus={t['genus']}, comps={t['num_mesh_components']} |",
        f"| **Topological Defects** | non-manifold edges={t['num_non_manifold_edges']}, non-manifold verts={t['num_non_manifold_vertices']}, "
        f"flipped seams={t['num_inconsistent_orientation_edges']}, dup faces={t['num_extra_duplicate_faces']}, "
        f"boundary loops={t['num_boundary_loops']} ({t['num_boundary_edges']} edges) |",
        f"| **Geometric Validity** | degenerate faces={g['num_degenerate_faces']}, self-intersecting faces={si_str}, "
        f"coincident vertex pairs={g['num_coincident_vertex_pairs']}, area={g['total_surface_area']:.6f} |",
        f"| **Features** | sharp edges (>={fe['sharp_angle_threshold_deg']:.0f} deg)={fe['num_sharp_edges']}, "
        f"max dihedral={fe['max_dihedral_deg']:.2f} deg |",
        f"| **Mesh Quality** | min angle={q.get('min_angle_deg_min', 0.0):.2f} deg "
        f"(p05={q.get('min_angle_deg_p05', 0.0):.2f}, med={q.get('min_angle_deg_median', 0.0):.2f}), "
        f"AR med={q.get('aspect_ratio_median', 0.0):.3f} (p95={q.get('aspect_ratio_p95', 0.0):.3f}) |",
        f"| **Hard Defects** | {', '.join(d['hard_defects']) if d['hard_defects'] else 'None'} |",
        f"| **Ambiguous Warnings** | {', '.join(d['ambiguous_warnings']) if d['ambiguous_warnings'] else 'None'} |",
    ]
    return "\n".join(lines)
