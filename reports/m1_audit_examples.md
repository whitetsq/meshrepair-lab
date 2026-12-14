# M1 Mesh Audit Example Reports

- **Benchmark Version**: `M1-v1.0`
- **Master Seed**: `2026`
- **Unique Objects**: `39`
- **Split Counts**: `{'train': 40, 'test_T1': 20, 'val': 5, 'test_T2': 10, 'test_clean_noop': 7, 'test_T3': 4}`

## E01_plane — Damaged Sample (`train_E01_plane_0001`, object `E01_plane_obj_000`)
- **SHA-256 Fingerprint**: `a034d5e2f893f6a9...` (read-only verified)
- **Audit Time**: `434.74 ms`
- **Diagnosis**: `needs_repair=True` | `topologically_valid=False` | `geometrically_valid=True`

| Dimension | Key Metrics |
| --- | --- |
| **Topology** | V=502 (used 502), E=1486, F=985, chi=1, genus=None, comps=1 |
| **Topological Defects** | non-manifold edges=0, non-manifold verts=0, flipped seams=0, dup faces=0, boundary loops=1 (17 edges) |
| **Geometric Validity** | degenerate faces=0, self-intersecting faces=0, coincident vertex pairs=0, area=11.558487 |
| **Features** | sharp edges (>=30 deg)=120, max dihedral=90.00 deg |
| **Mesh Quality** | min angle=30.93 deg (p05=30.93, med=44.83), AR med=1.207 (p95=1.345) |
| **Hard Defects** | open_boundary_loops (1 loops, 17 edges) |
| **Ambiguous Warnings** | None |

## E02_sphere — Damaged Sample (`train_E02_sphere_0017`, object `E02_sphere_obj_000`)
- **SHA-256 Fingerprint**: `723715b9d036d595...` (read-only verified)
- **Audit Time**: `351.25 ms`
- **Diagnosis**: `needs_repair=True` | `topologically_valid=False` | `geometrically_valid=True`

| Dimension | Key Metrics |
| --- | --- |
| **Topology** | V=640 (used 640), E=1905, F=1266, chi=1, genus=None, comps=1 |
| **Topological Defects** | non-manifold edges=0, non-manifold verts=0, flipped seams=0, dup faces=0, boundary loops=1 (12 edges) |
| **Geometric Validity** | degenerate faces=0, self-intersecting faces=0, coincident vertex pairs=0, area=16.258065 |
| **Features** | sharp edges (>=30 deg)=0, max dihedral=11.83 deg |
| **Mesh Quality** | min angle=21.57 deg (p05=33.33, med=47.26), AR med=1.061 (p95=1.359) |
| **Hard Defects** | open_boundary_loops (1 loops, 12 edges) |
| **Ambiguous Warnings** | None |

## E03_cylinder — Damaged Sample (`train_E03_cylinder_0033`, object `E03_cylinder_obj_000`)
- **SHA-256 Fingerprint**: `b3d9fbe84f7cbc3b...` (read-only verified)
- **Audit Time**: `573.17 ms`
- **Diagnosis**: `needs_repair=True` | `topologically_valid=False` | `geometrically_valid=True`

| Dimension | Key Metrics |
| --- | --- |
| **Topology** | V=643 (used 643), E=1909, F=1267, chi=1, genus=None, comps=1 |
| **Topological Defects** | non-manifold edges=0, non-manifold verts=0, flipped seams=0, dup faces=0, boundary loops=1 (17 edges) |
| **Geometric Validity** | degenerate faces=0, self-intersecting faces=0, coincident vertex pairs=0, area=7.928176 |
| **Features** | sharp edges (>=30 deg)=56, max dihedral=90.00 deg |
| **Mesh Quality** | min angle=12.25 deg (p05=12.86, med=36.82), AR med=1.251 (p95=2.514) |
| **Hard Defects** | open_boundary_loops (1 loops, 17 edges) |
| **Ambiguous Warnings** | None |

## E04_sharp_box — Damaged Sample (`train_E04_sharp_box_0049`, object `E04_sharp_box_obj_000`)
- **SHA-256 Fingerprint**: `cb3120847323e832...` (read-only verified)
- **Audit Time**: `633.76 ms`
- **Diagnosis**: `needs_repair=True` | `topologically_valid=False` | `geometrically_valid=True`

| Dimension | Key Metrics |
| --- | --- |
| **Topology** | V=677 (used 677), E=2015, F=1339, chi=1, genus=None, comps=1 |
| **Topological Defects** | non-manifold edges=0, non-manifold verts=0, flipped seams=0, dup faces=0, boundary loops=1 (13 edges) |
| **Geometric Validity** | degenerate faces=0, self-intersecting faces=0, coincident vertex pairs=0, area=8.475643 |
| **Features** | sharp edges (>=30 deg)=122, max dihedral=90.00 deg |
| **Mesh Quality** | min angle=33.64 deg (p05=33.64, med=35.31), AR med=1.269 (p95=1.294) |
| **Hard Defects** | open_boundary_loops (1 loops, 13 edges) |
| **Ambiguous Warnings** | None |

## E05_chamfer_block — Damaged Sample (`train_E05_chamfer_block_0065`, object `E05_chamfer_block_obj_000`)
- **SHA-256 Fingerprint**: `4bdb366d9a5c61d7...` (read-only verified)
- **Audit Time**: `708.81 ms`
- **Diagnosis**: `needs_repair=True` | `topologically_valid=False` | `geometrically_valid=True`

| Dimension | Key Metrics |
| --- | --- |
| **Topology** | V=678 (used 678), E=2012, F=1335, chi=1, genus=None, comps=1 |
| **Topological Defects** | non-manifold edges=0, non-manifold verts=0, flipped seams=0, dup faces=0, boundary loops=1 (19 edges) |
| **Geometric Validity** | degenerate faces=0, self-intersecting faces=0, coincident vertex pairs=0, area=12.414630 |
| **Features** | sharp edges (>=30 deg)=172, max dihedral=90.00 deg |
| **Mesh Quality** | min angle=3.93 deg (p05=7.75, med=25.80), AR med=1.490 (p95=5.230) |
| **Hard Defects** | open_boundary_loops (1 loops, 19 edges) |
| **Ambiguous Warnings** | None |

## T3_hex_prism — Damaged Sample (`test_T3_T3_hex_prism_0081`, object `T3_hex_prism_obj_000`)
- **SHA-256 Fingerprint**: `ec4c86cc376e8252...` (read-only verified)
- **Audit Time**: `955.25 ms`
- **Diagnosis**: `needs_repair=True` | `topologically_valid=False` | `geometrically_valid=True`

| Dimension | Key Metrics |
| --- | --- |
| **Topology** | V=911 (used 911), E=2716, F=1806, chi=1, genus=None, comps=1 |
| **Topological Defects** | non-manifold edges=0, non-manifold verts=0, flipped seams=0, dup faces=0, boundary loops=1 (14 edges) |
| **Geometric Validity** | degenerate faces=0, self-intersecting faces=0, coincident vertex pairs=0, area=21.473644 |
| **Features** | sharp edges (>=30 deg)=177, max dihedral=90.00 deg |
| **Mesh Quality** | min angle=5.82 deg (p05=7.31, med=41.86), AR med=1.213 (p95=4.469) |
| **Hard Defects** | open_boundary_loops (1 loops, 14 edges) |
| **Ambiguous Warnings** | None |

## T3_l_bracket — Damaged Sample (`test_T3_T3_l_bracket_0084`, object `T3_l_bracket_obj_000`)
- **SHA-256 Fingerprint**: `27823d9d2929453e...` (read-only verified)
- **Audit Time**: `590.43 ms`
- **Diagnosis**: `needs_repair=True` | `topologically_valid=False` | `geometrically_valid=True`

| Dimension | Key Metrics |
| --- | --- |
| **Topology** | V=650 (used 650), E=1929, F=1280, chi=1, genus=None, comps=1 |
| **Topological Defects** | non-manifold edges=0, non-manifold verts=0, flipped seams=0, dup faces=0, boundary loops=1 (18 edges) |
| **Geometric Validity** | degenerate faces=0, self-intersecting faces=0, coincident vertex pairs=0, area=12.759910 |
| **Features** | sharp edges (>=30 deg)=150, max dihedral=90.00 deg |
| **Mesh Quality** | min angle=43.44 deg (p05=43.44, med=44.40), AR med=1.207 (p95=1.209) |
| **Hard Defects** | open_boundary_loops (1 loops, 18 edges) |
| **Ambiguous Warnings** | None |

## Clean No-Op Reference (`test_clean_noop_E04_sharp_box_0063`, object `E04_sharp_box_obj_005`)
- **SHA-256 Fingerprint**: `c6574db9c44eaefd...` (read-only verified)
- **Audit Time**: `597.37 ms`
- **Diagnosis**: `needs_repair=False` | `topologically_valid=True` | `geometrically_valid=True`

| Dimension | Key Metrics |
| --- | --- |
| **Topology** | V=770 (used 770), E=2304, F=1536, chi=2, genus=0, comps=1 |
| **Topological Defects** | non-manifold edges=0, non-manifold verts=0, flipped seams=0, dup faces=0, boundary loops=0 (0 edges) |
| **Geometric Validity** | degenerate faces=0, self-intersecting faces=0, coincident vertex pairs=0, area=11.279519 |
| **Features** | sharp edges (>=30 deg)=136, max dihedral=90.00 deg |
| **Mesh Quality** | min angle=39.52 deg (p05=39.52, med=42.12), AR med=1.212 (p95=1.226) |
| **Hard Defects** | None |
| **Ambiguous Warnings** | None |
