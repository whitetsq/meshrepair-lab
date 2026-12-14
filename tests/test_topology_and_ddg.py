"""Cross-validation tests: hand-implemented topology & DDG vs libigl and trimesh."""

from __future__ import annotations

import igl
import numpy as np
import trimesh

from meshrepair_lab.core.geometry import (
    cotangent_laplacian,
    dihedral_angles_and_sharp_edges,
    face_normals_and_areas,
    triangle_quality_metrics,
    uniform_laplacian,
)
from meshrepair_lab.core.topology import (
    connected_components,
    detect_boundary_edges,
    detect_duplicate_faces,
    detect_non_manifold_edges,
    detect_non_manifold_vertices,
    euler_characteristic,
    extract_boundary_loops,
)
from meshrepair_lab.datasets.defects import punch_disk_hole
from meshrepair_lab.datasets.primitives import (
    make_chamfer_block,
    make_cylinder,
    make_l_bracket,
    make_sharp_box,
    make_sphere,
)


def test_face_normals_and_areas_match_libigl():
    v, f = make_sphere(radius=1.3, subdivisions=2, tangential_jitter=0.05, seed=7)
    res = face_normals_and_areas(v, f)

    igl_double_area = igl.doublearea(v, f)
    tm = trimesh.Trimesh(vertices=v, faces=f, process=False)

    np.testing.assert_allclose(res["double_areas"], igl_double_area, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res["face_areas"], 0.5 * igl_double_area, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res["face_normals"], tm.face_normals, rtol=1e-10, atol=1e-12)
    assert res["num_degenerate_faces"] == 0


def test_cotangent_laplacian_matches_libigl():
    v, f = make_sphere(radius=1.0, subdivisions=2, tangential_jitter=0.08, seed=42)
    L_ours, M_ours = cotangent_laplacian(v, f)
    L_igl = igl.cotmatrix(v, f)
    M_igl = igl.massmatrix(v, f, igl.MASSMATRIX_TYPE_BARYCENTRIC)

    diff_L = np.max(np.abs((L_ours - L_igl).toarray()))
    diff_M = np.max(np.abs((M_ours - M_igl).toarray()))
    assert diff_L < 1e-10, f"Cotangent Laplacian mismatch vs libigl: {diff_L}"
    assert diff_M < 1e-10, f"Barycentric mass matrix mismatch vs libigl: {diff_M}"

    # Constant vector must lie in nullspace of both uniform and cotangent Laplacian
    ones = np.ones(v.shape[0], dtype=np.float64)
    L_unif = uniform_laplacian(v.shape[0], f)
    assert np.max(np.abs(L_ours @ ones)) < 1e-11
    assert np.max(np.abs(L_unif @ ones)) < 1e-11


def test_euler_characteristic_and_genus():
    for v, f in (
        make_sphere(subdivisions=2),
        make_sharp_box(nx=4, ny=4, nz=4),
        make_cylinder(n_theta=16, n_z=6),
        make_chamfer_block(n_side=4, n_chamfer=2, n_z=6),
        make_l_bracket(n_sub=3, n_z=4),
    ):
        e = euler_characteristic(v.shape[0], f)
        tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
        assert e["euler_characteristic"] == tm.euler_number == 2
        assert e["is_closed_orientable_manifold"] is True
        assert e["genus"] == 0


def test_boundary_loops_match_libigl_after_hole():
    v, f = make_sharp_box(nx=8, ny=8, nz=8)
    hs = punch_disk_hole(v, f, target_num_faces=14, placement_mode="sharp_edge", seed=12)

    b_loops = extract_boundary_loops(hs.damaged_faces)
    igl_loop = igl.boundary_loop(hs.damaged_faces)

    assert b_loops["num_boundary_loops"] == 1
    assert set(b_loops["loops"][0]) == set(igl_loop.tolist())
    assert len(b_loops["loops"][0]) == len(igl_loop)
    assert detect_boundary_edges(hs.damaged_faces).shape[0] == len(igl_loop)


def test_sharp_edges_exact_on_box_and_chamfer():
    v_box, f_box = make_sharp_box(nx=4, ny=4, nz=4)
    sharp_box = dihedral_angles_and_sharp_edges(v_box, f_box, sharp_angle_deg=30.0)
    # 12 box edges * 4 segments = 48 sharp edges, each 90 degrees
    assert sharp_box["num_sharp_edges"] == 48
    np.testing.assert_allclose(sharp_box["max_dihedral_deg"], 90.0, atol=1e-6)

    v_ch, f_ch = make_chamfer_block(n_side=4, n_chamfer=2, n_z=4)
    sharp_ch = dihedral_angles_and_sharp_edges(v_ch, f_ch, sharp_angle_deg=30.0)
    # Chamfer has 45-degree bevel creases and 90-degree top/bottom rims
    assert sharp_ch["num_sharp_edges"] > 0
    np.testing.assert_allclose(sharp_ch["max_dihedral_deg"], 90.0, atol=1e-6)


def test_synthetic_topological_defects_detected():
    # 1. Non-manifold edge (3 triangles sharing edge (0, 1))
    v = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    nm_e = detect_non_manifold_edges(f)
    assert nm_e["num_non_manifold_edges"] == 1

    # 2. Pinch non-manifold vertex (two disconnected triangles touching at vertex 0)
    v_pinch = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
        dtype=np.float64,
    )
    f_pinch = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    nm_v = detect_non_manifold_vertices(v_pinch.shape[0], f_pinch)
    assert 0 in nm_v["non_manifold_vertices"]
    assert nm_v["num_non_manifold_vertices"] == 1

    # 3. Duplicate faces (same orientation + reversed)
    f_dup = np.array([[0, 1, 2], [1, 2, 0], [0, 2, 1]], dtype=np.int64)
    dup = detect_duplicate_faces(f_dup)
    assert dup["num_duplicate_groups"] == 1
    assert dup["num_extra_duplicate_faces"] == 2

    # 4. Inconsistent orientation seam (two faces sharing (0,1) in same direction)
    f_flip = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    nm_flip = detect_non_manifold_edges(f_flip)
    assert nm_flip["num_inconsistent_orientation_edges"] == 1

    # 5. Connected components + isolated vertex
    v_comp = np.zeros((7, 3), dtype=np.float64)
    f_comp = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)  # vertex 6 isolated
    cc = connected_components(v_comp.shape[0], f_comp)
    assert cc["num_mesh_components"] == 2
    assert cc["num_isolated_vertices"] == 1
    assert cc["isolated_vertices"] == [6]


def test_equilateral_triangle_quality_exact():
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, np.sqrt(3.0) / 2.0, 0.0]])
    f = np.array([[0, 1, 2]], dtype=np.int64)
    q = triangle_quality_metrics(v, f)
    np.testing.assert_allclose(q["min_angles_deg"][0], 60.0, atol=1e-9)
    np.testing.assert_allclose(q["aspect_ratios"][0], 1.0, atol=1e-9)
