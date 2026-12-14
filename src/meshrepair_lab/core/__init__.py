"""Core hand-implemented mesh I/O, topology, and discrete differential geometry."""

from .geometry import (
    cotangent_laplacian,
    detect_coincident_vertices,
    detect_self_intersections,
    dihedral_angles_and_sharp_edges,
    face_normals_and_areas,
    triangle_quality_metrics,
    uniform_laplacian,
    vertex_normals_area_weighted,
)
from .io import MeshData, load_mesh_raw, mesh_fingerprint, save_mesh_raw
from .topology import (
    connected_components,
    detect_boundary_edges,
    detect_duplicate_faces,
    detect_non_manifold_edges,
    detect_non_manifold_vertices,
    euler_characteristic,
    extract_boundary_loops,
    face_face_adjacency,
    k_ring_vertices,
    undirected_edge_incidence,
    vertex_face_adjacency,
    vertex_vertex_adjacency,
)

__all__ = [
    "MeshData",
    "load_mesh_raw",
    "save_mesh_raw",
    "mesh_fingerprint",
    "undirected_edge_incidence",
    "vertex_face_adjacency",
    "vertex_vertex_adjacency",
    "face_face_adjacency",
    "detect_duplicate_faces",
    "detect_non_manifold_edges",
    "detect_boundary_edges",
    "extract_boundary_loops",
    "detect_non_manifold_vertices",
    "connected_components",
    "euler_characteristic",
    "k_ring_vertices",
    "face_normals_and_areas",
    "vertex_normals_area_weighted",
    "triangle_quality_metrics",
    "dihedral_angles_and_sharp_edges",
    "uniform_laplacian",
    "cotangent_laplacian",
    "detect_coincident_vertices",
]
