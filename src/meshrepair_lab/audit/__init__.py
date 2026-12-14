"""Read-only Mesh Audit, Diagnosis, and Ground-Truth Evaluation Metrics."""

from .auditor import AuditReport, audit_mesh, format_audit_markdown
from .metrics import (
    evaluate_repair_against_gt,
    locality_preservation_metrics,
    normal_consistency_metrics,
    point_to_surface_metrics,
    sharp_edge_preservation_metrics,
)

__all__ = [
    "AuditReport",
    "audit_mesh",
    "format_audit_markdown",
    "point_to_surface_metrics",
    "normal_consistency_metrics",
    "sharp_edge_preservation_metrics",
    "locality_preservation_metrics",
    "evaluate_repair_against_gt",
]
