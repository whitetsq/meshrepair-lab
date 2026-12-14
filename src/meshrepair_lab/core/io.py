"""Lossless mesh I/O utilities.

Strictly avoids automatic vertex welding, face dropping, or vertex reordering
so that Audit operations remain 100% read-only on raw input assets.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


@dataclass
class MeshData:
    """Raw triangle mesh container preserving exact vertex/face ordering."""

    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray  # (M, 3) int64
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"Expected vertices shape (N, 3), got {self.vertices.shape}")
        if self.faces.size == 0:
            self.faces = np.zeros((0, 3), dtype=np.int64)
        elif self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"Expected faces shape (M, 3), got {self.faces.shape}")

    def copy(self) -> "MeshData":
        return MeshData(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            metadata=json.loads(json.dumps(self.metadata)),
        )


def mesh_fingerprint(vertices: np.ndarray, faces: np.ndarray) -> str:
    """Return a deterministic SHA-256 digest of exact (V, F) array contents."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    h = hashlib.sha256()
    h.update(str(v.shape).encode("utf-8"))
    h.update(v.tobytes())
    h.update(str(f.shape).encode("utf-8"))
    h.update(f.tobytes())
    return h.hexdigest()


def load_mesh_raw(path: str | Path) -> MeshData:
    """Load a triangle mesh without welding vertices or dropping degenerate faces."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Mesh file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".npz":
        data = np.load(p, allow_pickle=False)
        meta = {}
        if "metadata_json" in data:
            meta = json.loads(str(data["metadata_json"].item()))
        return MeshData(vertices=data["vertices"], faces=data["faces"], metadata=meta)

    loaded = trimesh.load(
        p,
        process=False,
        maintain_order=True,
        force="mesh",
    )
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh from {p}, got {type(loaded)}")

    return MeshData(
        vertices=np.array(loaded.vertices, dtype=np.float64, copy=True),
        faces=np.array(loaded.faces, dtype=np.int64, copy=True),
        metadata={"source_path": str(p)},
    )


def save_mesh_raw(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a triangle mesh without mutating vertex order or merging vertices."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)

    suffix = p.suffix.lower()
    if suffix == ".npz":
        payload: dict[str, Any] = {"vertices": v, "faces": f}
        if metadata is not None:
            payload["metadata_json"] = np.array(json.dumps(metadata, ensure_ascii=False))
        np.savez_compressed(p, **payload)
        return p

    if suffix == ".obj":
        # Direct writer guarantees exact vertex count, ordering, and float precision.
        lines = [f"v {x:.12g} {y:.12g} {z:.12g}\n" for x, y, z in v]
        lines.extend(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
        p.write_text("".join(lines), encoding="utf-8")
        return p

    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    mesh.export(p)
    return p
