"""Versioned record-only, shadow, and enforced promotion gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .contracts import EvaluationReport, ScaleMethod, ScaleRecord


@dataclass(frozen=True)
class GateRule:
    metric: str
    operator: str
    threshold: float
    unit: str | None = None
    required: bool = True

    def validate(self) -> "GateRule":
        if self.operator not in {"min", "max"}:
            raise ValueError("gate operator must be 'min' or 'max'")
        if self.unit not in {None, "fraction", "pixels", "degrees", "mm", "seconds", "bytes"}:
            raise ValueError(f"unsupported gate unit: {self.unit}")
        return self


@dataclass(frozen=True)
class GateSet:
    version: str
    rules: tuple[GateRule, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "rules": [asdict(rule.validate()) for rule in self.rules]}


def _lookup(metrics: dict[str, Any], dotted: str) -> Any:
    value: Any = metrics
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def apply_gates(report: EvaluationReport, gates: GateSet, mode: str,
                scale: ScaleRecord) -> EvaluationReport:
    """Apply calibrated rules without inventing missing thresholds.

    Shadow mode records the same pass/reject decision as enforcement but the
    caller must not use it to change the production alias.
    """
    if mode == "record_only":
        return EvaluationReport(report.candidate_id, mode="record_only",
                                metrics=report.metrics, decision="record_only").validate()
    if mode not in {"shadow", "enforced"}:
        raise ValueError(f"invalid gate mode: {mode}")
    scale.validate()
    reasons: list[str] = []
    skipped: list[str] = []
    for rule in gates.rules:
        rule.validate()
        if rule.unit == "mm" and scale.method == ScaleMethod.NORMALIZED_UNKNOWN:
            skipped.append(f"{rule.metric}: physical scale unknown")
            continue
        value = _lookup(report.metrics, rule.metric)
        if value is None:
            if rule.required:
                reasons.append(f"missing required metric: {rule.metric}")
            continue
        try:
            passed = float(value) >= rule.threshold if rule.operator == "min" else float(value) <= rule.threshold
        except (TypeError, ValueError):
            reasons.append(f"non-numeric metric: {rule.metric}")
            continue
        if not passed:
            reasons.append(f"{rule.metric}={value} violates {rule.operator} {rule.threshold}")
    metrics = dict(report.metrics)
    metrics["gate_audit"] = {"version": gates.version, "mode": mode, "skipped": skipped}
    return EvaluationReport(
        report.candidate_id, mode=mode, metrics=metrics, gate_version=gates.version,
        decision="reject" if reasons else "pass", reasons=reasons,
    ).validate()
