"""Reproducible procedural mesh generators, hole-punching defects, and anti-leakage splits."""

from .benchmark import BenchmarkSample, generate_m1_benchmark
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

__all__ = [
    "make_plane_slab",
    "make_sphere",
    "make_cylinder",
    "make_sharp_box",
    "make_chamfer_block",
    "make_hex_prism",
    "make_l_bracket",
    "random_similarity_transform",
    "HoleSample",
    "punch_disk_hole",
    "BenchmarkSample",
    "generate_m1_benchmark",
]
