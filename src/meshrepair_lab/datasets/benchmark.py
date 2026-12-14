"""Reproducible anti-leakage M1 benchmark builder (E01-E05 + T1/T2/T3 + Clean No-Op).

Anti-leakage guarantee (Review Principle #3):
- Every parametric object gets a unique `object_id`.
- `train`, `val`, `test_T2`, and `test_T3` have strictly disjoint `object_id` sets.
- `test_T1` intentionally reuses `train` `object_id`s with disjoint hole-punch seeds
  to test same-object / unseen-hole-location generalization.
- `test_clean_noop` contains defect-free clean meshes across all families to verify
  zero false positives in Audit and zero unintended changes in future Repair pipelines.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from meshrepair_lab.audit.auditor import audit_mesh
from meshrepair_lab.core.io import save_mesh_raw

from .defects import HoleSample, punch_disk_hole
from .primitives import (
    make_chamfer_block,
    make_cylinder,
    make_hex_prism,
    make_l_bracket,
    make_plane_slab,
    make_sharp_box,
    make_sphere,
    random_similarity_transform,
)


@dataclass
class BenchmarkSample:
    sample_id: str
    object_id: str
    family: str
    split: str
    is_clean_noop: bool
    npz_path: str
    metadata: dict[str, Any]


def _build_parametric_object(
    family: str,
    obj_index: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Create a varied parametric object for `family`, returning (V, F, hole_mode, params)."""
    rng = np.random.default_rng(seed)
    diag_modes = ("alternating", "regular", "reverse")
    diag_mode = diag_modes[obj_index % len(diag_modes)]

    if family == "E01_plane":
        w = float(rng.uniform(1.6, 2.6))
        d = float(rng.uniform(1.6, 2.6))
        t = float(rng.uniform(0.18, 0.35))
        sub = int(rng.choice([14, 16, 18, 20]))
        v, f = make_plane_slab(w, d, t, subdiv_xy=sub, subdiv_z=2, diagonal_mode=diag_mode)
        mode = "flat_interior"
        params = {"width": w, "depth": d, "thickness": t, "subdiv_xy": sub, "diag": diag_mode}

    elif family == "E02_sphere":
        r = float(rng.uniform(0.8, 1.3))
        sub = int(rng.choice([3, 3, 4]))
        jitter = float(rng.choice([0.0, 0.08, 0.14]))
        v, f = make_sphere(radius=r, subdivisions=sub, tangential_jitter=jitter, seed=seed + 5)
        mode = "random"
        params = {"radius": r, "subdivisions": sub, "tangential_jitter": jitter}

    elif family == "E03_cylinder":
        r = float(rng.uniform(0.6, 1.1))
        h = float(rng.uniform(1.6, 2.6))
        nt = int(rng.choice([28, 36, 44]))
        nz = int(rng.choice([12, 16, 20]))
        v, f = make_cylinder(r, h, n_theta=nt, n_z=nz, n_cap_rings=4, diagonal_mode=diag_mode)
        mode = "curved_side"
        params = {"radius": r, "height": h, "n_theta": nt, "n_z": nz, "diag": diag_mode}

    elif family == "E04_sharp_box":
        lx = float(rng.uniform(1.2, 2.0))
        ly = float(rng.uniform(1.1, 1.9))
        lz = float(rng.uniform(1.0, 1.8))
        nx = int(rng.choice([10, 12, 14]))
        ny = int(rng.choice([10, 12, 14]))
        nz = int(rng.choice([10, 12]))
        v, f = make_sharp_box(lx, ly, lz, nx=nx, ny=ny, nz=nz, diagonal_mode=diag_mode)
        mode = "sharp_edge"
        params = {"lx": lx, "ly": ly, "lz": lz, "nx": nx, "ny": ny, "nz": nz, "diag": diag_mode}

    elif family == "E05_chamfer_block":
        lx = float(rng.uniform(1.4, 2.2))
        ly = float(rng.uniform(1.2, 1.9))
        lz = float(rng.uniform(1.2, 1.8))
        ch = float(rng.uniform(0.20, 0.34))
        ns = int(rng.choice([6, 8, 10]))
        nc = int(rng.choice([3, 4, 5]))
        nz = int(rng.choice([10, 12, 14]))
        v, f = make_chamfer_block(
            lx, ly, lz, chamfer=ch, n_side=ns, n_chamfer=nc, n_z=nz, diagonal_mode=diag_mode
        )
        mode = "chamfer_strip"
        params = {
            "lx": lx,
            "ly": ly,
            "lz": lz,
            "chamfer": ch,
            "n_side": ns,
            "n_chamfer": nc,
            "n_z": nz,
            "diag": diag_mode,
        }

    elif family == "T3_hex_prism":
        r = float(rng.uniform(0.75, 1.2))
        h = float(rng.uniform(1.3, 2.0))
        ns = int(rng.choice([6, 8]))
        nz = int(rng.choice([10, 14]))
        v, f = make_hex_prism(r, h, n_side=ns, n_z=nz, diagonal_mode=diag_mode)
        mode = "sharp_edge"
        params = {"radius": r, "height": h, "n_side": ns, "n_z": nz, "diag": diag_mode}

    elif family == "T3_l_bracket":
        ax = float(rng.uniform(1.6, 2.2))
        ay = float(rng.uniform(1.5, 2.1))
        th = float(rng.uniform(0.55, 0.75))
        h = float(rng.uniform(1.0, 1.5))
        ns = int(rng.choice([4, 5, 6]))
        nz = int(rng.choice([8, 10]))
        v, f = make_l_bracket(ax, ay, th, h, n_sub=ns, n_z=nz, diagonal_mode=diag_mode)
        mode = "sharp_edge"
        params = {"arm_x": ax, "arm_y": ay, "thickness": th, "height": h, "n_sub": ns, "n_z": nz, "diag": diag_mode}

    else:
        raise ValueError(f"Unknown procedural family: {family}")

    v, xform = random_similarity_transform(v, seed=seed + 31, scale_range=(0.75, 1.35))
    params["transform"] = xform
    return v, f, mode, params


def _save_hole_sample_npz(path: Path, sample: HoleSample, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        gt_vertices=sample.gt_vertices,
        gt_faces=sample.gt_faces,
        damaged_vertices=sample.damaged_vertices,
        damaged_faces=sample.damaged_faces,
        gt_missing_face_mask=sample.gt_missing_face_mask,
        damaged_to_gt_vertex_map=sample.damaged_to_gt_vertex_map,
        damaged_boundary_vertex_mask=sample.damaged_boundary_vertex_mask,
        damaged_boundary_ring_vertex_mask=sample.damaged_boundary_ring_vertex_mask,
        damaged_protected_vertex_mask=sample.damaged_protected_vertex_mask,
        damaged_protected_face_mask=sample.damaged_protected_face_mask,
        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)),
    )


def generate_m1_benchmark(
    output_dir: str | Path,
    *,
    master_seed: int = 2026,
    train_objects_per_family: int = 4,
    val_objects_per_family: int = 1,
    t2_objects_per_family: int = 2,
    t3_objects_per_family: int = 2,
    holes_per_train_object: int = 2,
    export_obj_preview: bool = True,
    verify_self_intersections: bool = True,
) -> dict[str, Any]:
    """Generate the full reproducible M1 benchmark with strict object-ID splits.

    Split structure:
    - `train`: E01-E05 train objects, multiple holes per object
    - `val`: E01-E05 held-out validation objects (disjoint object_ids)
    - `test_T1`: same object_ids as `train`, different hole seeds/positions
    - `test_T2`: brand-new E01-E05 objects with varied dimensions/density/triangulation
    - `test_T3`: unseen geometry families (hex_prism, l_bracket)
    - `test_clean_noop`: defect-free clean meshes across all families
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(master_seed)

    core_families = [
        "E01_plane",
        "E02_sphere",
        "E03_cylinder",
        "E04_sharp_box",
        "E05_chamfer_block",
    ]
    t3_families = ["T3_hex_prism", "T3_l_bracket"]

    manifest_samples: list[dict[str, Any]] = []
    object_registry: dict[str, dict[str, Any]] = {}
    sample_counter = 0

    def register_and_save_hole(
        split: str,
        family: str,
        object_id: str,
        v_gt: np.ndarray,
        f_gt: np.ndarray,
        hole_mode: str,
        hole_seed: int,
        obj_params: dict[str, Any],
    ) -> None:
        nonlocal sample_counter
        sample_counter += 1
        target_faces = int(rng.integers(12, 26))
        hs = punch_disk_hole(
            v_gt,
            f_gt,
            target_num_faces=target_faces,
            placement_mode=hole_mode,
            seed=hole_seed,
        )
        sample_id = f"{split}_{family}_{sample_counter:04d}"
        rel_npz = Path(split) / f"{sample_id}.npz"
        audit_bad = audit_mesh(
            hs.damaged_vertices,
            hs.damaged_faces,
            expected_closed=True,
            check_self_intersections=verify_self_intersections,
        )
        meta = {
            "sample_id": sample_id,
            "object_id": object_id,
            "family": family,
            "split": split,
            "is_clean_noop": False,
            "object_params": obj_params,
            "hole_info": hs.hole_info,
            "damaged_audit_summary": {
                "num_vertices": audit_bad.topology["num_vertices_total"],
                "num_faces": audit_bad.topology["num_faces"],
                "num_boundary_loops": audit_bad.topology["num_boundary_loops"],
                "num_non_manifold_edges": audit_bad.topology["num_non_manifold_edges"],
                "num_non_manifold_vertices": audit_bad.topology["num_non_manifold_vertices"],
                "num_self_intersecting_faces": audit_bad.geometry_validity[
                    "num_self_intersecting_faces"
                ],
                "num_sharp_edges": audit_bad.features["num_sharp_edges"],
            },
        }
        _save_hole_sample_npz(out / rel_npz, hs, meta)

        if export_obj_preview and sample_counter <= 15:
            save_mesh_raw(out / "obj_previews" / f"{sample_id}_gt.obj", hs.gt_vertices, hs.gt_faces)
            save_mesh_raw(
                out / "obj_previews" / f"{sample_id}_damaged.obj",
                hs.damaged_vertices,
                hs.damaged_faces,
            )

        manifest_samples.append({"npz_path": str(rel_npz.as_posix()), **meta})

    # 1. Core families E01-E05
    for fam_idx, family in enumerate(core_families):
        total_objs = train_objects_per_family + val_objects_per_family + t2_objects_per_family
        for obj_i in range(total_objs):
            object_id = f"{family}_obj_{obj_i:03d}"
            obj_seed = master_seed * 100 + fam_idx * 1000 + obj_i * 37
            v_gt, f_gt, hole_mode, params = _build_parametric_object(family, obj_i, obj_seed)

            # Audit GT to ensure every ground-truth object is strictly clean & watertight
            gt_audit = audit_mesh(
                v_gt,
                f_gt,
                expected_closed=True,
                check_self_intersections=verify_self_intersections,
            )
            if gt_audit.diagnosis["needs_repair"]:
                raise RuntimeError(
                    f"Generated GT object {object_id} failed clean audit: "
                    f"{gt_audit.diagnosis['hard_defects']}"
                )

            if obj_i < train_objects_per_family:
                base_split = "train"
            elif obj_i < train_objects_per_family + val_objects_per_family:
                base_split = "val"
            else:
                base_split = "test_T2"

            object_registry[object_id] = {
                "family": family,
                "owner_split": base_split,
                "gt_fingerprint": gt_audit.fingerprint,
                "gt_faces": int(f_gt.shape[0]),
            }

            if base_split == "train":
                for h_i in range(holes_per_train_object):
                    register_and_save_hole(
                        "train",
                        family,
                        object_id,
                        v_gt,
                        f_gt,
                        hole_mode,
                        hole_seed=obj_seed + 5000 + h_i * 101,
                        obj_params=params,
                    )
                # T1: same object_id, disjoint hole seed/position
                register_and_save_hole(
                    "test_T1",
                    family,
                    object_id,
                    v_gt,
                    f_gt,
                    hole_mode,
                    hole_seed=obj_seed + 90000,
                    obj_params=params,
                )
            else:
                register_and_save_hole(
                    base_split,
                    family,
                    object_id,
                    v_gt,
                    f_gt,
                    hole_mode,
                    hole_seed=obj_seed + 7000,
                    obj_params=params,
                )

            # Save first T2 object per family into test_clean_noop (unmodified clean asset)
            if obj_i == train_objects_per_family + val_objects_per_family:
                sample_counter += 1
                sid = f"test_clean_noop_{family}_{sample_counter:04d}"
                rel_npz = Path("test_clean_noop") / f"{sid}.npz"
                meta = {
                    "sample_id": sid,
                    "object_id": object_id,
                    "family": family,
                    "split": "test_clean_noop",
                    "is_clean_noop": True,
                    "object_params": params,
                    "gt_fingerprint": gt_audit.fingerprint,
                }
                save_mesh_raw(out / rel_npz, v_gt, f_gt, metadata=meta)
                manifest_samples.append({"npz_path": str(rel_npz.as_posix()), **meta})

    # 2. T3 unseen structure families
    for fam_idx, family in enumerate(t3_families):
        for obj_i in range(t3_objects_per_family):
            object_id = f"{family}_obj_{obj_i:03d}"
            obj_seed = master_seed * 100 + 50000 + fam_idx * 1000 + obj_i * 37
            v_gt, f_gt, hole_mode, params = _build_parametric_object(family, obj_i, obj_seed)
            gt_audit = audit_mesh(
                v_gt,
                f_gt,
                expected_closed=True,
                check_self_intersections=verify_self_intersections,
            )
            if gt_audit.diagnosis["needs_repair"]:
                raise RuntimeError(
                    f"Generated T3 GT object {object_id} failed clean audit: "
                    f"{gt_audit.diagnosis['hard_defects']}"
                )

            object_registry[object_id] = {
                "family": family,
                "owner_split": "test_T3",
                "gt_fingerprint": gt_audit.fingerprint,
                "gt_faces": int(f_gt.shape[0]),
            }
            register_and_save_hole(
                "test_T3",
                family,
                object_id,
                v_gt,
                f_gt,
                hole_mode,
                hole_seed=obj_seed + 7000,
                obj_params=params,
            )
            if obj_i == 0:
                sample_counter += 1
                sid = f"test_clean_noop_{family}_{sample_counter:04d}"
                rel_npz = Path("test_clean_noop") / f"{sid}.npz"
                meta = {
                    "sample_id": sid,
                    "object_id": object_id,
                    "family": family,
                    "split": "test_clean_noop",
                    "is_clean_noop": True,
                    "object_params": params,
                    "gt_fingerprint": gt_audit.fingerprint,
                }
                save_mesh_raw(out / rel_npz, v_gt, f_gt, metadata=meta)
                manifest_samples.append({"npz_path": str(rel_npz.as_posix()), **meta})

    split_counts: dict[str, int] = {}
    for item in manifest_samples:
        s = item["split"]
        split_counts[s] = split_counts.get(s, 0) + 1

    manifest = {
        "benchmark_version": "M1-v1.0",
        "master_seed": int(master_seed),
        "split_counts": split_counts,
        "num_unique_objects": len(object_registry),
        "object_registry": object_registry,
        "samples": manifest_samples,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
