"""Parametric watertight procedural triangle mesh generators (E01-E05 + T3).

All generators produce clean, closed, consistently outward-oriented, manifold,
self-intersection-free triangle meshes with controllable density, triangulation
diagonal pattern, rotation, and scale.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _ensure_outward_orientation(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Flip face winding globally if signed volume is negative."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).copy()
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        f = f[:, [0, 2, 1]]
    return f


def _subdivide_and_weld_quads(
    quad_grids: list[np.ndarray],
    diagonal_mode: str = "alternating",
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a list of (H+1, W+1, 3) vertex grids into a single welded watertight triangle mesh.

    Shared boundary vertices across adjacent patch grids are merged strictly by spatial
    quantization at construction time (NOT during Audit!).
    """
    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []
    inv_tol = 1.0 / tol

    def get_vid(pt: np.ndarray) -> int:
        key = (
            int(np.round(pt[0] * inv_tol)),
            int(np.round(pt[1] * inv_tol)),
            int(np.round(pt[2] * inv_tol)),
        )
        idx = vert_map.get(key)
        if idx is None:
            idx = len(verts)
            vert_map[key] = idx
            verts.append(pt.copy())
        return idx

    for g_idx, grid in enumerate(quad_grids):
        h, w, _ = grid.shape
        ids = np.empty((h, w), dtype=np.int64)
        for r in range(h):
            for c in range(w):
                ids[r, c] = get_vid(grid[r, c])

        for r in range(h - 1):
            for c in range(w - 1):
                a = int(ids[r, c])
                b = int(ids[r, c + 1])
                d = int(ids[r + 1, c])
                e = int(ids[r + 1, c + 1])
                if diagonal_mode == "regular":
                    use_main = True
                elif diagonal_mode == "reverse":
                    use_main = False
                else:  # alternating
                    use_main = ((r + c + g_idx) % 2) == 0

                if use_main:
                    faces.append((a, b, e))
                    faces.append((a, e, d))
                else:
                    faces.append((a, b, d))
                    faces.append((b, e, d))

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    f_arr = _ensure_outward_orientation(v_arr, f_arr)
    return v_arr, f_arr


def _make_box_grid(
    lx: float,
    ly: float,
    lz: float,
    nx: int,
    ny: int,
    nz: int,
    diagonal_mode: str = "alternating",
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight subdivided box centered at origin with exact sharp 90-deg edges."""
    xs = np.linspace(-0.5 * lx, 0.5 * lx, nx + 1)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1)
    zs = np.linspace(-0.5 * lz, 0.5 * lz, nz + 1)

    grids: list[np.ndarray] = []

    # +Z (top): u=x, v=y -> outward +Z
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    grids.append(np.stack([xx, yy, np.full_like(xx, 0.5 * lz)], axis=-1))

    # -Z (bottom): u=x, v=y reversed -> outward -Z
    xx, yy = np.meshgrid(xs, ys[::-1], indexing="xy")
    grids.append(np.stack([xx, yy, np.full_like(xx, -0.5 * lz)], axis=-1))

    # +Y (front): u=x reversed, v=z -> outward +Y
    xx, zz = np.meshgrid(xs[::-1], zs, indexing="xy")
    grids.append(np.stack([xx, np.full_like(xx, 0.5 * ly), zz], axis=-1))

    # -Y (back): u=x, v=z -> outward -Y
    xx, zz = np.meshgrid(xs, zs, indexing="xy")
    grids.append(np.stack([xx, np.full_like(xx, -0.5 * ly), zz], axis=-1))

    # +X (right): u=y, v=z -> outward +X
    yy, zz = np.meshgrid(ys, zs, indexing="xy")
    grids.append(np.stack([np.full_like(yy, 0.5 * lx), yy, zz], axis=-1))

    # -X (left): u=y reversed, v=z -> outward -X
    yy, zz = np.meshgrid(ys[::-1], zs, indexing="xy")
    grids.append(np.stack([np.full_like(yy, -0.5 * lx), yy, zz], axis=-1))

    return _subdivide_and_weld_quads(grids, diagonal_mode=diagonal_mode)


def make_plane_slab(
    width: float = 2.0,
    depth: float = 2.0,
    thickness: float = 0.25,
    subdiv_xy: int = 16,
    subdiv_z: int = 2,
    diagonal_mode: str = "alternating",
) -> tuple[np.ndarray, np.ndarray]:
    """E01: Flat watertight plate whose top/bottom faces serve as planar hole targets."""
    return _make_box_grid(
        lx=width,
        ly=depth,
        lz=thickness,
        nx=subdiv_xy,
        ny=subdiv_xy,
        nz=subdiv_z,
        diagonal_mode=diagonal_mode,
    )


def make_sharp_box(
    lx: float = 1.6,
    ly: float = 1.4,
    lz: float = 1.2,
    nx: int = 12,
    ny: int = 12,
    nz: int = 10,
    diagonal_mode: str = "alternating",
) -> tuple[np.ndarray, np.ndarray]:
    """E04: Subdivided rectangular prism with exact 90-degree sharp edges."""
    return _make_box_grid(
        lx=lx,
        ly=ly,
        lz=lz,
        nx=nx,
        ny=ny,
        nz=nz,
        diagonal_mode=diagonal_mode,
    )


def make_sphere(
    radius: float = 1.0,
    subdivisions: int = 3,
    tangential_jitter: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """E02: Subdivided icosphere with optional tangential triangulation perturbation on exact sphere."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    v = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )

    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}
        verts_list = v.tolist()
        new_faces: list[tuple[int, int, int]] = []

        def midpoint(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            idx = mid_cache.get(key)
            if idx is None:
                p = 0.5 * (np.array(verts_list[i]) + np.array(verts_list[j]))
                p /= np.linalg.norm(p)
                idx = len(verts_list)
                verts_list.append(p.tolist())
                mid_cache[key] = idx
            return idx

        for a, b, c in f:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])

        v = np.asarray(verts_list, dtype=np.float64)
        f = np.asarray(new_faces, dtype=np.int64)

    if tangential_jitter > 0.0:
        rng = np.random.default_rng(seed)
        # Estimate average edge length to keep perturbation safe from triangle inversion
        edge_len = float(np.linalg.norm(v[f[0, 1]] - v[f[0, 0]]))
        noise = rng.normal(0.0, tangential_jitter * edge_len, size=v.shape)
        # Project noise onto tangent plane then re-normalize onto exact unit sphere
        radial = np.sum(noise * v, axis=1, keepdims=True) * v
        v = v + (noise - radial)
        v /= np.linalg.norm(v, axis=1, keepdims=True)

    v = v * radius
    f = _ensure_outward_orientation(v, f)
    return v, f


def make_cylinder(
    radius: float = 0.8,
    height: float = 2.0,
    n_theta: int = 36,
    n_z: int = 16,
    n_cap_rings: int = 4,
    diagonal_mode: str = "alternating",
) -> tuple[np.ndarray, np.ndarray]:
    """E03: Closed watertight cylinder with subdivided side wall and concentric-ring caps."""
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(-0.5 * height, 0.5 * height, n_z + 1)

    verts: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []

    # Side wall vertices: (n_z + 1, n_theta)
    side_ids = np.empty((n_z + 1, n_theta), dtype=np.int64)
    for iz, z in enumerate(zs):
        for it, th in enumerate(thetas):
            side_ids[iz, it] = len(verts)
            verts.append(np.array([radius * np.cos(th), radius * np.sin(th), z]))

    for iz in range(n_z):
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            a = int(side_ids[iz, it])
            b = int(side_ids[iz, it_next])
            c = int(side_ids[iz + 1, it_next])
            d = int(side_ids[iz + 1, it])
            use_main = (
                True
                if diagonal_mode == "regular"
                else False
                if diagonal_mode == "reverse"
                else ((iz + it) % 2 == 0)
            )
            if use_main:
                faces.append((a, b, c))
                faces.append((a, c, d))
            else:
                faces.append((a, b, d))
                faces.append((b, c, d))

    # Helper to build concentric ring cap matching boundary ring `outer_ring_ids`
    def add_cap(z_val: float, outer_ring_ids: np.ndarray, flip: bool) -> None:
        rings: list[np.ndarray] = [outer_ring_ids]
        for r_idx in range(n_cap_rings - 1, 0, -1):
            frac = r_idx / n_cap_rings
            ring = np.empty(n_theta, dtype=np.int64)
            for it, th in enumerate(thetas):
                ring[it] = len(verts)
                verts.append(np.array([radius * frac * np.cos(th), radius * frac * np.sin(th), z_val]))
            rings.append(ring)

        center_id = len(verts)
        verts.append(np.array([0.0, 0.0, z_val]))

        # Connect concentric rings
        for ri in range(len(rings) - 1):
            r_out = rings[ri]
            r_in = rings[ri + 1]
            for it in range(n_theta):
                it_next = (it + 1) % n_theta
                a, b = int(r_out[it]), int(r_out[it_next])
                c, d = int(r_in[it_next]), int(r_in[it])
                t1, t2 = (a, b, c), (a, c, d)
                if flip:
                    faces.append((t1[0], t1[2], t1[1]))
                    faces.append((t2[0], t2[2], t2[1]))
                else:
                    faces.append(t1)
                    faces.append(t2)

        # Innermost fan to center
        inner = rings[-1]
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            tri = (int(inner[it]), int(inner[it_next]), center_id)
            faces.append((tri[0], tri[2], tri[1]) if flip else tri)

    add_cap(0.5 * height, side_ids[-1], flip=False)
    add_cap(-0.5 * height, side_ids[0], flip=True)

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = _ensure_outward_orientation(v_arr, np.asarray(faces, dtype=np.int64))
    return v_arr, f_arr


def _extrude_polygon_watertight(
    poly_2d: np.ndarray,
    height: float,
    n_z: int = 12,
    cap_subdiv_steps: int = 2,
    diagonal_mode: str = "alternating",
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude a closed CCW 2D polygon into a watertight subdivided prism.

    Each polygon segment is already subdivided in `poly_2d` so side walls and
    concentric/fan caps share exact boundary vertices.
    """
    n_p = poly_2d.shape[0]
    zs = np.linspace(-0.5 * height, 0.5 * height, n_z + 1)
    verts: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []

    side_ids = np.empty((n_z + 1, n_p), dtype=np.int64)
    for iz, z in enumerate(zs):
        for ip in range(n_p):
            side_ids[iz, ip] = len(verts)
            verts.append(np.array([poly_2d[ip, 0], poly_2d[ip, 1], z]))

    for iz in range(n_z):
        for ip in range(n_p):
            ip_next = (ip + 1) % n_p
            a = int(side_ids[iz, ip])
            b = int(side_ids[iz, ip_next])
            c = int(side_ids[iz + 1, ip_next])
            d = int(side_ids[iz + 1, ip])
            use_main = (
                True
                if diagonal_mode == "regular"
                else False
                if diagonal_mode == "reverse"
                else ((iz + ip) % 2 == 0)
            )
            if use_main:
                faces.append((a, b, c))
                faces.append((a, c, d))
            else:
                faces.append((a, b, d))
                faces.append((b, c, d))

    # Star-shaped centroid cap (valid for convex polygons like chamfered rect / hexagon)
    centroid = np.mean(poly_2d, axis=0)

    def add_star_cap(z_val: float, outer_ids: np.ndarray, flip: bool) -> None:
        rings: list[np.ndarray] = [outer_ids]
        for s_idx in range(cap_subdiv_steps - 1, 0, -1):
            frac = s_idx / cap_subdiv_steps
            ring = np.empty(n_p, dtype=np.int64)
            for ip in range(n_p):
                pt = centroid + frac * (poly_2d[ip] - centroid)
                ring[ip] = len(verts)
                verts.append(np.array([pt[0], pt[1], z_val]))
            rings.append(ring)

        cid = len(verts)
        verts.append(np.array([centroid[0], centroid[1], z_val]))

        for ri in range(len(rings) - 1):
            r_out, r_in = rings[ri], rings[ri + 1]
            for ip in range(n_p):
                ip_next = (ip + 1) % n_p
                a, b, c, d = int(r_out[ip]), int(r_out[ip_next]), int(r_in[ip_next]), int(r_in[ip])
                for tri in ((a, b, c), (a, c, d)):
                    faces.append((tri[0], tri[2], tri[1]) if flip else tri)

        inner = rings[-1]
        for ip in range(n_p):
            ip_next = (ip + 1) % n_p
            tri = (int(inner[ip]), int(inner[ip_next]), cid)
            faces.append((tri[0], tri[2], tri[1]) if flip else tri)

    add_star_cap(0.5 * height, side_ids[-1], flip=False)
    add_star_cap(-0.5 * height, side_ids[0], flip=True)

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = _ensure_outward_orientation(v_arr, np.asarray(faces, dtype=np.int64))
    return v_arr, f_arr


def _sample_polygon_edges(corners: np.ndarray, seg_counts: list[int]) -> np.ndarray:
    """Subdivide each segment of a closed 2D polygon into `seg_counts[i]` uniform pieces."""
    pts: list[np.ndarray] = []
    n = corners.shape[0]
    for i in range(n):
        p0 = corners[i]
        p1 = corners[(i + 1) % n]
        k = seg_counts[i]
        for s in range(k):
            t = s / k
            pts.append((1.0 - t) * p0 + t * p1)
    return np.asarray(pts, dtype=np.float64)


def make_chamfer_block(
    lx: float = 1.8,
    ly: float = 1.4,
    lz: float = 1.4,
    chamfer: float = 0.28,
    n_side: int = 8,
    n_chamfer: int = 4,
    n_z: int = 12,
    diagonal_mode: str = "alternating",
) -> tuple[np.ndarray, np.ndarray]:
    """E05: Mechanical block with 45-degree chamfered vertical edges (two 45-deg creases per corner)."""
    hx, hy = 0.5 * lx, 0.5 * ly
    c = min(chamfer, 0.4 * min(hx, hy))
    # CCW octagon (4 flat sides + 4 bevels)
    corners = np.array(
        [
            [-hx + c, -hy],
            [hx - c, -hy],
            [hx, -hy + c],
            [hx, hy - c],
            [hx - c, hy],
            [-hx + c, hy],
            [-hx, hy - c],
            [-hx, -hy + c],
        ],
        dtype=np.float64,
    )
    seg_counts = [n_side, n_chamfer, n_side, n_chamfer, n_side, n_chamfer, n_side, n_chamfer]
    poly = _sample_polygon_edges(corners, seg_counts)
    return _extrude_polygon_watertight(
        poly,
        height=lz,
        n_z=n_z,
        cap_subdiv_steps=3,
        diagonal_mode=diagonal_mode,
    )


def make_hex_prism(
    radius: float = 0.9,
    height: float = 1.6,
    n_side: int = 6,
    n_z: int = 12,
    diagonal_mode: str = "alternating",
) -> tuple[np.ndarray, np.ndarray]:
    """T3 unseen structure: Regular hexagonal prism with 60-degree exterior dihedral creases."""
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    corners = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    poly = _sample_polygon_edges(corners, [n_side] * 6)
    return _extrude_polygon_watertight(
        poly,
        height=height,
        n_z=n_z,
        cap_subdiv_steps=3,
        diagonal_mode=diagonal_mode,
    )


def make_l_bracket(
    arm_x: float = 1.8,
    arm_y: float = 1.6,
    thickness: float = 0.65,
    height: float = 1.2,
    n_sub: int = 5,
    n_z: int = 10,
    diagonal_mode: str = "alternating",
) -> tuple[np.ndarray, np.ndarray]:
    """T3 unseen non-convex structure: Watertight L-bracket with concave 90-deg inner corner.

    Constructed as the union of 3 aligned grid blocks (corner + X-arm + Y-arm) with
    conforming shared boundaries so the surface is strictly watertight and manifold.
    """
    # Split L-shape into 3 rectangular cells in XY:
    # Cell A (corner): [0, t] x [0, t]
    # Cell B (X-arm):  [t, arm_x] x [0, t]
    # Cell C (Y-arm):  [0, t] x [t, arm_y]
    t = thickness
    nx_t = max(3, n_sub)
    nx_arm = max(4, int(round(n_sub * (arm_x - t) / t)))
    ny_arm = max(4, int(round(n_sub * (arm_y - t) / t)))

    x0 = np.linspace(0.0, t, nx_t + 1)
    x1 = np.linspace(t, arm_x, nx_arm + 1)
    y0 = np.linspace(0.0, t, nx_t + 1)
    y1 = np.linspace(t, arm_y, ny_arm + 1)
    zs = np.linspace(-0.5 * height, 0.5 * height, n_z + 1)

    grids: list[np.ndarray] = []

    def add_xy_patch(xs: np.ndarray, ys: np.ndarray, z_val: float, flip: bool) -> None:
        yy_arr = ys[::-1] if flip else ys
        xx, yy = np.meshgrid(xs, yy_arr, indexing="xy")
        grids.append(np.stack([xx, yy, np.full_like(xx, z_val)], axis=-1))

    # Top (+Z) and Bottom (-Z) for 3 cells
    for xs, ys in ((x0, y0), (x1, y0), (x0, y1)):
        add_xy_patch(xs, ys, 0.5 * height, flip=False)
        add_xy_patch(xs, ys, -0.5 * height, flip=True)

    # Outer perimeter walls (6 segments around the L-contour, outward normals):
    # 1) Bottom edge y=0, x in [0, arm_x], outward -Y
    x_full = np.concatenate([x0[:-1], x1])
    xx, zz = np.meshgrid(x_full, zs, indexing="xy")
    grids.append(np.stack([xx, np.zeros_like(xx), zz], axis=-1))

    # 2) Right end of X-arm x=arm_x, y in [0, t], outward +X
    yy, zz = np.meshgrid(y0, zs, indexing="xy")
    grids.append(np.stack([np.full_like(yy, arm_x), yy, zz], axis=-1))

    # 3) Inner horizontal edge y=t, x in [t, arm_x] reversed, outward +Y
    xx, zz = np.meshgrid(x1[::-1], zs, indexing="xy")
    grids.append(np.stack([xx, np.full_like(xx, t), zz], axis=-1))

    # 4) Inner vertical edge x=t, y in [t, arm_y], outward +X
    yy, zz = np.meshgrid(y1, zs, indexing="xy")
    grids.append(np.stack([np.full_like(yy, t), yy, zz], axis=-1))

    # 5) Top end of Y-arm y=arm_y, x in [0, t] reversed, outward +Y
    xx, zz = np.meshgrid(x0[::-1], zs, indexing="xy")
    grids.append(np.stack([xx, np.full_like(xx, arm_y), zz], axis=-1))

    # 6) Left edge x=0, y in [0, arm_y] reversed, outward -X
    y_full = np.concatenate([y0[:-1], y1])
    yy, zz = np.meshgrid(y_full[::-1], zs, indexing="xy")
    grids.append(np.stack([np.zeros_like(yy), yy, zz], axis=-1))

    v, f = _subdivide_and_weld_quads(grids, diagonal_mode=diagonal_mode)
    # Center around origin
    v = v - 0.5 * (v.min(axis=0) + v.max(axis=0))
    return v, f


def random_similarity_transform(
    vertices: np.ndarray,
    seed: int,
    scale_range: tuple[float, float] = (0.7, 1.4),
    apply_rotation: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply deterministic random 3D rotation and uniform scale (preserves exact geometry ratios)."""
    rng = np.random.default_rng(seed)
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    if apply_rotation:
        rot_mat = Rotation.random(random_state=rng).as_matrix()
    else:
        rot_mat = np.eye(3, dtype=np.float64)

    v_out = (np.asarray(vertices, dtype=np.float64) @ rot_mat.T) * scale
    info = {
        "scale": scale,
        "rotation_matrix": rot_mat.tolist(),
    }
    return v_out, info
