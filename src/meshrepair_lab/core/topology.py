"""Hand-implemented triangle mesh topology primitives (pure NumPy + SciPy).

All functions are read-only and never mutate input vertex/face arrays.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np
from scipy import sparse


def undirected_edge_incidence(
    faces: np.ndarray,
) -> dict[tuple[int, int], list[tuple[int, int, int]]]:
    """Map each undirected edge (min(u,v), max(u,v)) to incident (face_idx, u, v) half-edges."""
    f = np.asarray(faces, dtype=np.int64)
    incidence: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for fi in range(f.shape[0]):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            incidence[key].append((fi, u, v))
    return dict(incidence)


def vertex_face_adjacency(num_vertices: int, faces: np.ndarray) -> list[list[int]]:
    """Return for each vertex index the list of incident face indices."""
    f = np.asarray(faces, dtype=np.int64)
    vf: list[list[int]] = [[] for _ in range(num_vertices)]
    for fi in range(f.shape[0]):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        vf[a].append(fi)
        if b != a:
            vf[b].append(fi)
        if c != a and c != b:
            vf[c].append(fi)
    return vf


def vertex_vertex_adjacency(num_vertices: int, faces: np.ndarray) -> sparse.csr_matrix:
    """Build symmetric binary vertex-vertex adjacency CSR matrix (zero diagonal)."""
    f = np.asarray(faces, dtype=np.int64)
    if f.shape[0] == 0:
        return sparse.csr_matrix((num_vertices, num_vertices), dtype=np.int8)

    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 1], f[:, 2], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0], f[:, 2]])
    mask = rows != cols
    rows = rows[mask]
    cols = cols[mask]
    data = np.ones(rows.shape[0], dtype=np.int8)
    adj = sparse.coo_matrix((data, (rows, cols)), shape=(num_vertices, num_vertices)).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1
    return adj


def face_face_adjacency(faces: np.ndarray) -> list[list[int]]:
    """Return for each face the sorted list of adjacent faces sharing an undirected edge."""
    f = np.asarray(faces, dtype=np.int64)
    incidence = undirected_edge_incidence(f)
    neighbors: list[set[int]] = [set() for _ in range(f.shape[0])]
    for inc in incidence.values():
        if len(inc) < 2:
            continue
        fids = [entry[0] for entry in inc]
        for fi in fids:
            for fj in fids:
                if fi != fj:
                    neighbors[fi].add(fj)
    return [sorted(s) for s in neighbors]


def detect_duplicate_faces(faces: np.ndarray) -> dict[str, Any]:
    """Detect combinatorially duplicate faces (both same-orientation and reversed)."""
    f = np.asarray(faces, dtype=np.int64)
    by_sorted: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    by_oriented: dict[tuple[int, int, int], list[int]] = defaultdict(list)

    for fi in range(f.shape[0]):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        sorted_key = tuple(sorted((a, b, c)))
        by_sorted[sorted_key].append(fi)
        # Canonical cyclic rotation preserves triangle orientation
        rotations = ((a, b, c), (b, c, a), (c, a, b))
        oriented_key = min(rotations)
        by_oriented[oriented_key].append(fi)

    dup_combinatorial = [idxs for idxs in by_sorted.values() if len(idxs) > 1]
    dup_same_orientation = [idxs for idxs in by_oriented.values() if len(idxs) > 1]
    extra_faces = sum(len(idxs) - 1 for idxs in dup_combinatorial)

    return {
        "duplicate_face_groups": dup_combinatorial,
        "same_orientation_duplicate_groups": dup_same_orientation,
        "num_duplicate_groups": len(dup_combinatorial),
        "num_extra_duplicate_faces": extra_faces,
    }


def detect_non_manifold_edges(faces: np.ndarray) -> dict[str, Any]:
    """Detect edges incident to >2 faces and 2-face edges with inconsistent orientation."""
    incidence = undirected_edge_incidence(faces)
    non_manifold_edges: list[tuple[int, int]] = []
    inconsistent_orientation_edges: list[tuple[int, int]] = []

    for edge_key, inc in incidence.items():
        if len(inc) > 2:
            non_manifold_edges.append(edge_key)
        elif len(inc) == 2:
            # In a consistently oriented manifold mesh, the two half-edges have opposite directions
            _, u0, v0 = inc[0]
            _, u1, v1 = inc[1]
            if (u0, v0) == (u1, v1):
                inconsistent_orientation_edges.append(edge_key)

    return {
        "non_manifold_edges": non_manifold_edges,
        "num_non_manifold_edges": len(non_manifold_edges),
        "inconsistent_orientation_edges": inconsistent_orientation_edges,
        "num_inconsistent_orientation_edges": len(inconsistent_orientation_edges),
    }


def detect_boundary_edges(faces: np.ndarray) -> np.ndarray:
    """Return directed boundary half-edges (u, v) whose undirected edge has incidence 1."""
    incidence = undirected_edge_incidence(faces)
    boundary: list[tuple[int, int]] = []
    for inc in incidence.values():
        if len(inc) == 1:
            _, u, v = inc[0]
            boundary.append((u, v))
    if not boundary:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(boundary, dtype=np.int64)


def extract_boundary_loops(faces: np.ndarray) -> dict[str, Any]:
    """Trace directed boundary half-edges into ordered loops (or open chains at pinches).

    At a simple manifold boundary, every boundary vertex has in-degree = out-degree = 1,
    yielding closed directed cycles. If a vertex has out-degree > 1 (pinch boundary vertex),
    each edge is still traversed once and flagged as a non-simple boundary junction.
    """
    b_edges = detect_boundary_edges(faces)
    if b_edges.shape[0] == 0:
        return {
            "num_boundary_edges": 0,
            "num_boundary_loops": 0,
            "loops": [],
            "has_non_simple_boundary_vertex": False,
        }

    out_adj: dict[int, list[int]] = defaultdict(list)
    in_deg: dict[int, int] = defaultdict(int)
    for u, v in b_edges:
        out_adj[int(u)].append(int(v))
        in_deg[int(v)] += 1

    has_non_simple = any(len(vs) != 1 for vs in out_adj.values()) or any(
        in_deg[u] != 1 for u in out_adj
    )

    # Track remaining directed boundary edges by index
    remaining: dict[int, deque[int]] = {u: deque(vs) for u, vs in out_adj.items()}
    loops: list[list[int]] = []

    for start_u in sorted(remaining.keys()):
        while remaining[start_u]:
            loop = [start_u]
            curr = remaining[start_u].popleft()
            while curr != start_u:
                loop.append(curr)
                if curr in remaining and remaining[curr]:
                    curr = remaining[curr].popleft()
                else:
                    break
            loops.append(loop)

    return {
        "num_boundary_edges": int(b_edges.shape[0]),
        "num_boundary_loops": len(loops),
        "loops": loops,
        "loop_lengths": [len(lp) for lp in loops],
        "has_non_simple_boundary_vertex": has_non_simple,
    }


def detect_non_manifold_vertices(num_vertices: int, faces: np.ndarray) -> dict[str, Any]:
    """Detect combinatorial non-manifold vertices via exact link-graph inspection.

    A referenced vertex v is combinatorially manifold iff its link graph
    (edges opposite to v across all triangles incident to v) is either a single
    simple cycle (interior vertex) or a single simple path (boundary vertex):
    - Every vertex in the link has degree <= 2, AND
    - The link graph has exactly 1 connected component.
    """
    f = np.asarray(faces, dtype=np.int64)
    vf = vertex_face_adjacency(num_vertices, f)
    non_manifold_verts: list[int] = []

    for v in range(num_vertices):
        inc_faces = vf[v]
        if not inc_faces:
            continue

        link_adj: dict[int, list[int]] = defaultdict(list)
        degenerate_incident = False
        for fi in inc_faces:
            a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
            others = [x for x in (a, b, c) if x != v]
            if len(others) != 2 or others[0] == others[1]:
                degenerate_incident = True
                continue
            x, y = others[0], others[1]
            link_adj[x].append(y)
            link_adj[y].append(x)

        if degenerate_incident:
            non_manifold_verts.append(v)
            continue

        if not link_adj:
            continue

        # Check max degree in link graph (multi-edges also increase len(nbrs) > 2)
        if any(len(nbrs) > 2 for nbrs in link_adj.values()):
            non_manifold_verts.append(v)
            continue

        # Check connectivity of link graph (multiple fans -> >1 component -> pinch vertex)
        visited: set[int] = set()
        start = next(iter(link_adj))
        q = deque([start])
        visited.add(start)
        while q:
            curr = q.popleft()
            for nxt in link_adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)

        if len(visited) != len(link_adj):
            non_manifold_verts.append(v)

    return {
        "non_manifold_vertices": non_manifold_verts,
        "num_non_manifold_vertices": len(non_manifold_verts),
    }


def connected_components(num_vertices: int, faces: np.ndarray) -> dict[str, Any]:
    """Compute vertex-connected components (via faces) and list unreferenced vertices."""
    f = np.asarray(faces, dtype=np.int64)
    referenced = np.zeros(num_vertices, dtype=bool)
    if f.shape[0] > 0:
        referenced[f.ravel()] = True
    isolated_vertices = np.flatnonzero(~referenced)

    adj = vertex_vertex_adjacency(num_vertices, f)
    n_comp_all, labels = sparse.csgraph.connected_components(adj, directed=False)

    # Filter to components that actually have at least one face
    face_comp_labels = labels[f[:, 0]] if f.shape[0] > 0 else np.zeros(0, dtype=np.int64)
    unique_face_comps, face_counts = np.unique(face_comp_labels, return_counts=True)

    return {
        "num_mesh_components": int(len(unique_face_comps)),
        "component_face_counts": [int(c) for c in sorted(face_counts, reverse=True)],
        "num_isolated_vertices": int(isolated_vertices.shape[0]),
        "isolated_vertices": isolated_vertices.tolist(),
        "vertex_component_labels": labels,
        "num_total_vertex_components": int(n_comp_all),
    }


def euler_characteristic(num_vertices: int, faces: np.ndarray) -> dict[str, Any]:
    """Compute V_used, E, F, Euler characteristic chi = V_used - E + F, and genus if applicable."""
    f = np.asarray(faces, dtype=np.int64)
    v_used = int(np.unique(f).shape[0]) if f.shape[0] > 0 else 0
    incidence = undirected_edge_incidence(f)
    e_count = len(incidence)
    f_count = int(f.shape[0])
    chi = v_used - e_count + f_count

    nm_edges = detect_non_manifold_edges(f)
    b_edges = detect_boundary_edges(f)
    comps = connected_components(num_vertices, f)

    genus: int | None = None
    is_closed_orientable_manifold = (
        f_count > 0
        and nm_edges["num_non_manifold_edges"] == 0
        and nm_edges["num_inconsistent_orientation_edges"] == 0
        and b_edges.shape[0] == 0
        and detect_non_manifold_vertices(num_vertices, f)["num_non_manifold_vertices"] == 0
    )
    if is_closed_orientable_manifold and comps["num_mesh_components"] == 1:
        # chi = 2 - 2g  =>  g = (2 - chi) / 2
        if (2 - chi) % 2 == 0 and (2 - chi) >= 0:
            genus = (2 - chi) // 2

    return {
        "num_vertices_total": int(num_vertices),
        "num_vertices_referenced": v_used,
        "num_edges": e_count,
        "num_faces": f_count,
        "euler_characteristic": int(chi),
        "is_closed_orientable_manifold": bool(is_closed_orientable_manifold),
        "genus": genus,
    }


def k_ring_vertices(
    num_vertices: int,
    faces: np.ndarray,
    seed_vertices: np.ndarray | list[int],
    k: int,
) -> np.ndarray:
    """Return sorted array of vertices within combinatorial distance <= k from seed_vertices."""
    seeds = np.asarray(seed_vertices, dtype=np.int64).ravel()
    if seeds.size == 0 or k < 0:
        return np.zeros(0, dtype=np.int64)

    adj = vertex_vertex_adjacency(num_vertices, faces)
    visited = np.zeros(num_vertices, dtype=bool)
    frontier = np.unique(seeds)
    visited[frontier] = True

    for _ in range(k):
        if frontier.size == 0:
            break
        sub = adj[frontier]
        next_verts = np.unique(sub.indices)
        next_verts = next_verts[~visited[next_verts]]
        visited[next_verts] = True
        frontier = next_verts

    return np.flatnonzero(visited)
