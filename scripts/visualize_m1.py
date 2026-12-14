"""Generate clean offscreen visualizations of M1 benchmark samples for Review 1.

Produces:
1. `m1_benchmark_overview.png`: Multi-panel render of E01-E05 + T3 damaged meshes
   highlighting the hole boundary loop (red) and sharp creases (amber).
2. `m1_quality_distributions.png`: Minimum interior angle & aspect ratio distributions
   across the benchmark families.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from meshrepair_lab.core.geometry import dihedral_angles_and_sharp_edges, triangle_quality_metrics
from meshrepair_lab.core.topology import detect_boundary_edges


def _to_pv_polydata(vertices: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    n_f = faces.shape[0]
    cells = np.hstack([np.full((n_f, 1), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
    return pv.PolyData(vertices, cells)


def _edges_to_pv_lines(vertices: np.ndarray, edges: np.ndarray) -> pv.PolyData | None:
    if edges.shape[0] == 0:
        return None
    n_e = edges.shape[0]
    lines = np.hstack([np.full((n_e, 1), 2, dtype=np.int64), edges.astype(np.int64)]).ravel()
    return pv.PolyData(vertices, lines=lines)


def _render_mesh_rgb(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    boundary_edges: np.ndarray | None = None,
    sharp_edges: np.ndarray | None = None,
    highlight_face_mask: np.ndarray | None = None,
    focus_points: np.ndarray | None = None,
    window_size: tuple[int, int] = (640, 540),
) -> np.ndarray:
    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("#11161d")

    mesh = _to_pv_polydata(vertices, faces)
    if highlight_face_mask is not None and np.any(highlight_face_mask):
        colors = np.zeros((faces.shape[0], 3), dtype=np.uint8)
        colors[:] = np.array([150, 175, 200], dtype=np.uint8)
        colors[highlight_face_mask] = np.array([235, 95, 75], dtype=np.uint8)
        mesh.cell_data["rgb"] = colors
        plotter.add_mesh(
            mesh,
            scalars="rgb",
            rgb=True,
            show_edges=True,
            edge_color="#283545",
            line_width=0.6,
            smooth_shading=False,
        )
    else:
        plotter.add_mesh(
            mesh,
            color="#8fb3d9",
            show_edges=True,
            edge_color="#283545",
            line_width=0.6,
            smooth_shading=False,
        )

    if sharp_edges is not None and sharp_edges.shape[0] > 0:
        s_pd = _edges_to_pv_lines(vertices, sharp_edges)
        if s_pd is not None:
            plotter.add_mesh(s_pd, color="#f5b041", line_width=2.6)

    if boundary_edges is not None and boundary_edges.shape[0] > 0:
        b_pd = _edges_to_pv_lines(vertices, boundary_edges)
        if b_pd is not None:
            plotter.add_mesh(b_pd, color="#ff3b30", line_width=5.0)

    # Aim camera directly at focus_points (or hole boundary) so GT & Damaged match camera
    if focus_points is None and boundary_edges is not None and boundary_edges.shape[0] > 0:
        focus_points = vertices[np.unique(boundary_edges.ravel())]

    if focus_points is not None and focus_points.shape[0] > 0:
        center = vertices.mean(axis=0)
        hole_dir = focus_points.mean(axis=0) - center
        norm = float(np.linalg.norm(hole_dir))
        if norm > 1e-6:
            hole_dir /= norm
        else:
            hole_dir = np.array([1.0, 1.0, 0.8])
            hole_dir /= np.linalg.norm(hole_dir)
        # Slight angle offset so both sides of a sharp crease are clearly visible
        ortho = np.cross(hole_dir, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(ortho) < 1e-3:
            ortho = np.cross(hole_dir, np.array([0.0, 1.0, 0.0]))
        ortho /= np.linalg.norm(ortho)
        cam_dir = hole_dir + 0.35 * ortho + 0.25 * np.cross(ortho, hole_dir)
        cam_dir /= np.linalg.norm(cam_dir)
        diag = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
        plotter.camera_position = [
            (center + cam_dir * (1.85 * diag)).tolist(),
            center.tolist(),
            [0.0, 0.0, 1.0],
        ]
    else:
        plotter.camera_position = "iso"

    img = plotter.screenshot(return_img=True)
    plotter.close()
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Render M1 benchmark overview & quality plots.")
    parser.add_argument("--bench-dir", type=Path, default=Path("data/generated/m1_v1"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    manifest = json.loads((args.bench_dir / "manifest.json").read_text(encoding="utf-8"))
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    target_families = [
        "E01_plane",
        "E02_sphere",
        "E03_cylinder",
        "E04_sharp_box",
        "E05_chamfer_block",
        "T3_l_bracket",
    ]

    picked: list[dict] = []
    for fam in target_families:
        match = next(
            (s for s in manifest["samples"] if not s["is_clean_noop"] and s["family"] == fam),
            None,
        )
        if match is not None:
            picked.append(match)

    # Figure 1: 2x3 grid of damaged meshes with red boundary loop & amber sharp edges
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), facecolor="#0d1117")
    fig.suptitle(
        "M1 Procedural Benchmark Samples (Red = Hole Boundary Loop | Amber = Sharp Creases >= 30 deg)",
        color="white",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    quality_by_family: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for ax, item in zip(axes.ravel(), picked):
        data = np.load(args.bench_dir / item["npz_path"], allow_pickle=False)
        v_bad = data["damaged_vertices"]
        f_bad = data["damaged_faces"]
        b_edges = detect_boundary_edges(f_bad)
        s_edges = dihedral_angles_and_sharp_edges(v_bad, f_bad, sharp_angle_deg=30.0)["sharp_edges"]

        q = triangle_quality_metrics(v_bad, f_bad)
        quality_by_family[item["family"]] = (q["min_angles_deg"], q["aspect_ratios"])

        img = _render_mesh_rgb(v_bad, f_bad, boundary_edges=b_edges, sharp_edges=s_edges)
        ax.imshow(img)
        ax.set_axis_off()
        hi = item["hole_info"]
        ax.set_title(
            f"{item['family']} ({item['split']})\n"
            f"V={v_bad.shape[0]}, F={f_bad.shape[0]} | removed={hi['num_removed_faces']}F, loop={hi['boundary_loop_length']}E",
            color="#e6edf3",
            fontsize=10.5,
            pad=6,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1_path = args.fig_dir / "m1_benchmark_overview.png"
    fig.savefig(fig1_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Figure 2: GT vs Damaged comparison on E04_sharp_box & E05_chamfer_block
    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10), facecolor="#0d1117")
    fig2.suptitle(
        "Three-Region Ground-Truth Partition (Left: GT with Missing Region Red | Right: Damaged Mesh)",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    for row_idx, fam in enumerate(("E04_sharp_box", "E05_chamfer_block")):
        item = next(s for s in manifest["samples"] if not s["is_clean_noop"] and s["family"] == fam)
        data = np.load(args.bench_dir / item["npz_path"], allow_pickle=False)
        v_gt, f_gt = data["gt_vertices"], data["gt_faces"]
        v_bad, f_bad = data["damaged_vertices"], data["damaged_faces"]
        miss_mask = data["gt_missing_face_mask"]
        b_edges = detect_boundary_edges(f_bad)
        s_gt = dihedral_angles_and_sharp_edges(v_gt, f_gt, sharp_angle_deg=30.0)["sharp_edges"]
        s_bad = dihedral_angles_and_sharp_edges(v_bad, f_bad, sharp_angle_deg=30.0)["sharp_edges"]

        focus_pts = v_bad[np.unique(b_edges.ravel())]
        img_gt = _render_mesh_rgb(
            v_gt,
            f_gt,
            sharp_edges=s_gt,
            highlight_face_mask=miss_mask,
            focus_points=focus_pts,
        )
        img_bad = _render_mesh_rgb(
            v_bad,
            f_bad,
            boundary_edges=b_edges,
            sharp_edges=s_bad,
            focus_points=focus_pts,
        )

        axes2[row_idx, 0].imshow(img_gt)
        axes2[row_idx, 0].set_axis_off()
        axes2[row_idx, 0].set_title(f"{fam} — Ground Truth (red = deleted patch)", color="#e6edf3", fontsize=10.5)

        axes2[row_idx, 1].imshow(img_bad)
        axes2[row_idx, 1].set_axis_off()
        axes2[row_idx, 1].set_title(f"{fam} — Damaged Input (red = boundary loop)", color="#e6edf3", fontsize=10.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2_path = args.fig_dir / "m1_gt_vs_damaged_sharp_chamfer.png"
    fig2.savefig(fig2_path, dpi=150, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    # Figure 3: Triangle quality distributions across families
    fig3, (ax_a, ax_r) = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = list(quality_by_family.keys())
    min_angles_list = [quality_by_family[k][0] for k in labels]
    ar_list = [np.clip(quality_by_family[k][1], 1.0, 5.0) for k in labels]

    ax_a.boxplot(min_angles_list, tick_labels=labels, patch_artist=True)
    ax_a.axhline(15.0, color="crimson", linestyle="--", linewidth=1.2, label="15 deg threshold")
    ax_a.set_title("Minimum Interior Angle Distribution (deg)")
    ax_a.set_ylabel("Degrees")
    ax_a.tick_params(axis="x", rotation=22)
    ax_a.legend()
    ax_a.grid(alpha=0.3)

    ax_r.boxplot(ar_list, tick_labels=labels, patch_artist=True)
    ax_r.axhline(1.0, color="seagreen", linestyle="--", linewidth=1.2, label="Equilateral (1.0)")
    ax_r.set_title("Triangle Aspect Ratio R/(2r) (clipped at 5.0)")
    ax_r.set_ylabel("Aspect Ratio")
    ax_r.tick_params(axis="x", rotation=22)
    ax_r.legend()
    ax_r.grid(alpha=0.3)

    plt.tight_layout()
    fig3_path = args.fig_dir / "m1_quality_distributions.png"
    fig3.savefig(fig3_path, dpi=150)
    plt.close(fig3)

    print("Saved figures:", fig1_path, fig2_path, fig3_path)


if __name__ == "__main__":
    main()
