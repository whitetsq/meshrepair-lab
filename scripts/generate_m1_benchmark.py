"""Generate the reproducible M1 procedural benchmark and example audit reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from meshrepair_lab.audit.auditor import audit_mesh, format_audit_markdown
from meshrepair_lab.datasets.benchmark import generate_m1_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate M1 benchmark and sample audit reports.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/generated/m1_v1"),
        help="Directory to write benchmark .npz files and manifest.json",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/m1_audit_examples.md"),
        help="Path to write example Markdown audit reports",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    manifest = generate_m1_benchmark(
        args.out_dir,
        master_seed=args.seed,
        train_objects_per_family=4,
        val_objects_per_family=1,
        t2_objects_per_family=2,
        t3_objects_per_family=2,
        holes_per_train_object=2,
        export_obj_preview=True,
        verify_self_intersections=True,
    )

    # Build a curated Markdown audit report covering 1 damaged sample per family + 1 clean No-Op
    seen_families: set[str] = set()
    sections: list[str] = [
        "# M1 Mesh Audit Example Reports",
        "",
        f"- **Benchmark Version**: `{manifest['benchmark_version']}`",
        f"- **Master Seed**: `{manifest['master_seed']}`",
        f"- **Unique Objects**: `{manifest['num_unique_objects']}`",
        f"- **Split Counts**: `{manifest['split_counts']}`",
        "",
    ]

    for item in manifest["samples"]:
        if item["is_clean_noop"]:
            continue
        fam = item["family"]
        if fam in seen_families:
            continue
        seen_families.add(fam)
        data = np.load(args.out_dir / item["npz_path"], allow_pickle=False)
        rep_bad = audit_mesh(data["damaged_vertices"], data["damaged_faces"], expected_closed=True)
        sections.append(
            format_audit_markdown(
                rep_bad,
                title=f"{fam} — Damaged Sample (`{item['sample_id']}`, object `{item['object_id']}`)",
            )
        )
        sections.append("")

    # Also add a Clean No-Op example
    clean_item = next(s for s in manifest["samples"] if s["is_clean_noop"] and s["family"] == "E04_sharp_box")
    clean_data = np.load(args.out_dir / clean_item["npz_path"], allow_pickle=False)
    rep_clean = audit_mesh(clean_data["vertices"], clean_data["faces"], expected_closed=True)
    sections.append(
        format_audit_markdown(
            rep_clean,
            title=f"Clean No-Op Reference (`{clean_item['sample_id']}`, object `{clean_item['object_id']}`)",
        )
    )
    sections.append("")

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(sections), encoding="utf-8")

    print("Generated M1 benchmark:", args.out_dir)
    print("Split counts:", manifest["split_counts"])
    print("Wrote example audit report:", args.report_path)


if __name__ == "__main__":
    main()
