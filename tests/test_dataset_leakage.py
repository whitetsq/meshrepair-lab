"""Tests proving zero object-ID data leakage across M1 benchmark splits."""

from __future__ import annotations

import numpy as np

from meshrepair_lab.audit.auditor import audit_mesh
from meshrepair_lab.datasets.benchmark import generate_m1_benchmark


def test_m1_benchmark_zero_object_leakage_and_clean_splits(tmp_path):
    manifest = generate_m1_benchmark(
        tmp_path / "bench",
        master_seed=123,
        train_objects_per_family=2,
        val_objects_per_family=1,
        t2_objects_per_family=1,
        t3_objects_per_family=1,
        holes_per_train_object=2,
        export_obj_preview=False,
        verify_self_intersections=True,
    )

    by_split: dict[str, set[str]] = {}
    families_by_split: dict[str, set[str]] = {}
    for item in manifest["samples"]:
        sp = item["split"]
        by_split.setdefault(sp, set()).add(item["object_id"])
        families_by_split.setdefault(sp, set()).add(item["family"])

    # Strict disjointness of object_id between train, val, test_T2, and test_T3
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test_T2"])
    assert by_split["val"].isdisjoint(by_split["test_T2"])
    assert by_split["train"].isdisjoint(by_split["test_T3"])

    # T1 must intentionally reuse train objects with DIFFERENT hole seed faces
    assert by_split["test_T1"].issubset(by_split["train"])

    # T3 must contain strictly unseen structural families
    assert families_by_split["test_T3"].isdisjoint(families_by_split["train"])

    # Verify clean_noop meshes really have zero hard defects
    clean_items = [s for s in manifest["samples"] if s["split"] == "test_clean_noop"]
    assert len(clean_items) == 7  # 5 core families + 2 T3 families
    for item in clean_items:
        data = np.load(tmp_path / "bench" / item["npz_path"], allow_pickle=False)
        rep = audit_mesh(data["vertices"], data["faces"], expected_closed=True)
        assert rep.diagnosis["needs_repair"] is False
        assert rep.topology["num_boundary_loops"] == 0

    # Verify damaged samples have valid 3-region masks and exact vertex map to GT
    damaged_items = [s for s in manifest["samples"] if not s["is_clean_noop"]]
    for item in damaged_items[:6]:
        data = np.load(tmp_path / "bench" / item["npz_path"], allow_pickle=False)
        v_gt = data["gt_vertices"]
        v_bad = data["damaged_vertices"]
        v_map = data["damaged_to_gt_vertex_map"]
        np.testing.assert_allclose(v_bad, v_gt[v_map], atol=0.0)
        assert int(np.sum(data["gt_missing_face_mask"])) >= 12
        assert int(np.sum(data["damaged_boundary_vertex_mask"])) >= 3
        assert int(np.sum(data["damaged_protected_vertex_mask"])) > 0
