"""Tests guaranteeing Audit is strictly read-only, catches all defects, and respects clean No-Op."""

from __future__ import annotations

import numpy as np

from meshrepair_lab.audit.auditor import audit_mesh, format_audit_markdown
from meshrepair_lab.audit.metrics import evaluate_repair_against_gt
from meshrepair_lab.core.io import load_mesh_raw, mesh_fingerprint, save_mesh_raw
from meshrepair_lab.datasets.defects import punch_disk_hole
from meshrepair_lab.datasets.primitives import make_sharp_box, make_sphere


def test_audit_is_strictly_readonly_and_clean_noop_has_zero_defects():
    v, f = make_sharp_box(nx=6, ny=6, nz=6)
    fp_before = mesh_fingerprint(v, f)

    report = audit_mesh(v, f, expected_closed=True, check_self_intersections=True)
    fp_after = mesh_fingerprint(v, f)

    assert fp_before == fp_after == report.fingerprint
    assert report.diagnosis["needs_repair"] is False
    assert report.diagnosis["is_topologically_valid"] is True
    assert report.diagnosis["is_geometrically_valid"] is True
    assert report.topology["num_boundary_loops"] == 0
    assert report.geometry_validity["num_self_intersecting_faces"] == 0
    assert report.geometry_validity["num_degenerate_faces"] == 0

    md = format_audit_markdown(report, title="Clean Box Audit")
    assert "needs_repair=False" in md


def test_audit_preserves_coincident_seam_vertices_without_welding(tmp_path):
    # Two separate triangles sharing geometric coordinates at a seam (e.g., UV seam)
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],  # coincident with vertex 1
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],  # coincident with vertex 2
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)

    obj_path = save_mesh_raw(tmp_path / "uv_seam.obj", v, f)
    reloaded = load_mesh_raw(obj_path)

    # Lossless I/O must NOT merge the coincident vertices
    assert reloaded.vertices.shape[0] == 6
    assert reloaded.faces.shape[0] == 2

    report = audit_mesh(
        reloaded.vertices,
        reloaded.faces,
        expected_closed=False,
        check_self_intersections=True,
    )
    assert report.geometry_validity["num_coincident_vertex_pairs"] == 2
    assert any("coincident_vertices" in w for w in report.diagnosis["ambiguous_warnings"])
    # Open shell with expected_closed=False should not falsely flag open boundary as hard defect
    assert report.diagnosis["needs_repair"] is False


def test_audit_detects_self_intersection_and_degenerate_face():
    # Two perpendicular intersecting triangles + 1 zero-area degenerate triangle
    v = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.3, -1.0],
            [0.0, 0.3, 1.0],
            [0.0, 0.8, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],  # collinear -> zero area
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int64)

    report = audit_mesh(v, f, expected_closed=False, check_self_intersections=True)
    assert report.geometry_validity["num_degenerate_faces"] == 1
    assert report.geometry_validity["num_self_intersecting_faces"] == 2
    assert report.diagnosis["needs_repair"] is True
    assert report.diagnosis["is_geometrically_valid"] is False

    # Folded-back adjacent triangles sharing an edge (dihedral 180 deg) must also be caught
    v_fold = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    f_fold = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)
    rep_fold = audit_mesh(v_fold, f_fold, expected_closed=False, check_self_intersections=True)
    assert rep_fold.geometry_validity["num_self_intersecting_faces"] == 2


def test_gt_metrics_zero_error_on_perfect_reconstruction():
    v, f = make_sphere(subdivisions=2)
    hs = punch_disk_hole(v, f, target_num_faces=10, placement_mode="random", seed=3)

    # Perfect repair == GT itself
    eval_res = evaluate_repair_against_gt(
        hs.damaged_vertices,
        hs.damaged_faces,
        hs.gt_vertices,
        hs.gt_faces,
        hs.gt_vertices,
        hs.gt_faces,
        protected_face_mask=hs.damaged_protected_face_mask,
        gt_missing_face_mask=hs.gt_missing_face_mask,
        num_samples=4000,
        seed=0,
    )
    assert eval_res["geometric_accuracy"]["chamfer_l1"] < 1e-10
    assert eval_res["geometric_accuracy"]["hausdorff"] < 1e-10
    assert eval_res["geometric_accuracy"]["missing_region_gt_to_pred_max"] < 1e-10
    assert eval_res["normal_consistency"]["normal_angle_oriented_mean_deg"] < 1e-5
    assert eval_res["modification_locality"]["protected_surface_drift_max"] < 1e-10
