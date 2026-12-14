# MeshRepair Lab

**Learning-based Mesh Repair under Geometric Constraints** — starting from strictly verified mesh auditing, classical feature-preserving repair baselines, and lightweight geometry-aware learning, on the long-term path toward **Controllable Mesh-to-Mesh Generation**.

## Research Principles

1. **Do not presuppose AI beats classical algorithms**: M2 includes strong feature-preserving classical baselines (`B0` min-area, `B1` harmonic/biharmonic, `B2` remeshing + fairing, `B3` plane-fitting + sharp-edge extension). Proving a sub-problem does not need AI is a valid scientific outcome.
2. **Strict module separation**: `Audit (read-only)` → `Diagnosis` → `Repair (opt-in)` → `Validation`. Audit never mutates raw `(V, F)` inputs (enforced with SHA-256 pre/post fingerprints and lossless I/O).
3. **Anti-leakage 4-level evaluation (`T1–T4`)**: Dataset splits are assigned by **`object_id`** *before* punching holes, with varied dimensions, mesh densities, triangulation diagonal patterns, 3D rotations, and scales.
4. **Decoupled 7-dimension metrics**: Topological validity, geometric validity, geometric accuracy, feature preservation, mesh quality, modification locality, and compute cost are always reported separately (see [docs/metrics_definition.md](docs/metrics_definition.md)).
5. **Hand-implement first, cross-validate against libraries**: Core topology & discrete differential geometry operators are written from scratch in pure NumPy/SciPy and unit-tested against `libigl` and `trimesh`.

---

## Milestones

| Milestone | Scope | Status |
| --- | --- | --- |
| **M1** | Hand-written topology & DDG primitives, strictly read-only Audit + Diagnosis, anti-leakage E01–E05 + T3 + Clean No-Op benchmark | **Completed (Ready for Review 1)** |
| **M2** | Classical repair baselines (`B0–B3`) + automated multi-dimensional evaluation & failure-case catalog | Planned |
| **M3** | Lightweight hybrid repair (`B4`: classical topology init + neural geometry prediction + strict geometric validation) on Colab L4 | Planned |

---

## Repository Structure

```text
e:\MeshLab\
├── docs/
│   └── metrics_definition.md         # Formal mathematical definitions of all 7 evaluation dimensions
├── src/meshrepair_lab/
│   ├── core/
│   │   ├── io.py                     # Lossless mesh I/O (no auto-welding) + SHA-256 fingerprinting
│   │   ├── topology.py               # Hand-written adjacency, boundary loops, non-manifold E/V, Euler/genus, k-ring
│   │   └── geometry.py               # Hand-written normals, quality, dihedral/sharp edges, uniform & cotangent Laplacian, float64 AABB self-intersection
│   ├── audit/
│   │   ├── auditor.py                # Strictly read-only Audit + Diagnosis engine (JSON & Markdown output)
│   │   └── metrics.py                # GT Point-to-Surface, Chamfer, Hausdorff, Normal, Sharp-Edge, & Locality metrics
│   └── datasets/
│       ├── primitives.py             # Watertight E01-E05 + T3 (hex prism, L-bracket) procedural generators
│       ├── defects.py                # Verified single-loop disk hole punching + 3-region masks
│       └── benchmark.py              # Reproducible anti-leakage T1/T2/T3 + Clean No-Op dataset builder
├── scripts/
│   ├── generate_m1_benchmark.py      # Generates M1 benchmark + sample audit reports
│   └── visualize_m1.py               # Offscreen PyVista/Matplotlib figures for Review 1
├── reports/
│   ├── m1_audit_examples.md          # Generated example Audit reports
│   └── figures/                      # Rendered benchmark & quality distribution plots
└── tests/
    ├── test_topology_and_ddg.py      # Cross-validation vs libigl & trimesh
    ├── test_audit_readonly.py        # Immutability, UV seam preservation, self-intersection, GT zero-error checks
    └── test_dataset_leakage.py       # Zero object-ID leakage across train/val/T2/T3 + Clean No-Op checks
```

---

## Quickstart

```powershell
# 1. Run full unit & cross-validation test suite
.\.venv\Scripts\python.exe -m pytest -vv --basetemp=.\.pytest_tmp

# 2. Generate reproducible M1 benchmark & example Audit reports
.\.venv\Scripts\python.exe scripts\generate_m1_benchmark.py

# 3. Render Review 1 visualization figures
.\.venv\Scripts\python.exe scripts\visualize_m1.py
```

---

## Key M1 Benchmark Splits (`master_seed=2026`)

* **Core families (`E01–E05`)**: `E01_plane`, `E02_sphere`, `E03_cylinder`, `E04_sharp_box` (hole crossing 90° crease), `E05_chamfer_block` (hole crossing 45° bevel strip).
* **T1 (`test_T1`)**: Same `object_id`s as `train`, disjoint hole placements (in-object generalization).
* **T2 (`test_T2`)**: Strictly unseen `object_id`s with new dimensions, mesh densities, diagonal patterns, rotations, and scales (intra-class generalization).
* **T3 (`test_T3`)**: Strictly unseen geometric structures (`T3_hex_prism`, `T3_l_bracket` with concave 90° corner) never present in `train`/`val` (cross-structure generalization).
* **Clean No-Op (`test_clean_noop`)**: Unmodified watertight reference meshes across all 7 families to verify zero false positives in Audit and zero unwanted edits in M2/M3.
