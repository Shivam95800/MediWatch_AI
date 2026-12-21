"""Pure, deterministic alert trigger evaluation (rule thresholds, anomaly, model risk).

Educational reference bands loosely inspired by NEWS2-style physiological thresholds.
NOT clinical advice. Zero database or WebSocket imports keep this trivially testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.schemas.alert import AlertSeverityEnum, AlertSourceTypeEnum


@dataclass(frozen=True)
class CandidateAlert:
    """Unsaved alert trigger produced by rule, anomaly, or model-risk evaluators."""

    patient_id: str
    patient_code: str
    data_source: str
    source_type: AlertSourceTypeEnum
    rule_or_model: str
    severity: AlertSeverityEnum
    message: str
    trigger_value: float | None
    threshold: float | None

    @property
    def dedupe_key(self) -> str:
        return f"{self.patient_code}:{self.source_type.value}:{self.rule_or_model}:{self.severity.value}"


def _rule_alert(
    patient_id: str,
    patient_code: str,
    data_source: str,
    rule_name: str,
    severity: AlertSeverityEnum,
    message: str,
    value: float,
    threshold: float,
) -> CandidateAlert:
    prefix = "Simulated " if data_source == "simulated" else ""
    return CandidateAlert(
        patient_id=patient_id,
        patient_code=patient_code,
        data_source=data_source,
        source_type=AlertSourceTypeEnum.RULE,
        rule_or_model=rule_name,
        severity=severity,
        message=f"{prefix}{message}",
        trigger_value=round(value, 2),
        threshold=round(threshold, 2),
    )


def evaluate_vital_rules(
    *,
    patient_id: str,
    patient_code: str,
    data_source: str,
    reading: dict[str, Any],
) -> list[CandidateAlert]:
    """Check one vital reading against NEWS2-inspired educational threshold bands."""
    alerts: list[CandidateAlert] = []

    hr = reading.get("hr")
    if hr is not None:
        if hr < 40.0 or hr > 130.0:
            thresh = 40.0 if hr < 40.0 else 130.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "hr_threshold",
                    AlertSeverityEnum.CRITICAL,
                    f"HR is {hr:.1f} bpm (critical band <40 or >130 bpm).",
                    hr,
                    thresh,
                )
            )
        elif hr < 50.0 or hr >= 100.0:
            thresh = 50.0 if hr < 50.0 else 100.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "hr_threshold",
                    AlertSeverityEnum.WARNING,
                    f"HR is {hr:.1f} bpm (warning band <50 or >=100 bpm).",
                    hr,
                    thresh,
                )
            )

    spo2 = reading.get("spo2")
    if spo2 is not None:
        if spo2 < 92.0:
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "spo2_threshold",
                    AlertSeverityEnum.CRITICAL,
                    f"SpO2 dropped to {spo2:.1f}% (critical threshold <92%).",
                    spo2,
                    92.0,
                )
            )
        elif spo2 < 95.0:
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "spo2_threshold",
                    AlertSeverityEnum.WARNING,
                    f"SpO2 dropped to {spo2:.1f}% (warning band 92-94.9%).",
                    spo2,
                    95.0,
                )
            )

    temp = reading.get("temp_c")
    if temp is not None:
        if temp <= 35.0 or temp > 39.0:
            thresh = 35.0 if temp <= 35.0 else 39.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "temp_threshold",
                    AlertSeverityEnum.CRITICAL,
                    f"Temperature is {temp:.2f} C (critical <=35.0 or >39.0 C).",
                    temp,
                    thresh,
                )
            )
        elif temp <= 36.0 or temp > 38.0:
            thresh = 36.0 if temp <= 36.0 else 38.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "temp_threshold",
                    AlertSeverityEnum.WARNING,
                    f"Temperature is {temp:.2f} C (warning 35.1-36.0 or 38.1-39.0 C).",
                    temp,
                    thresh,
                )
            )

    rr = reading.get("rr")
    if rr is not None:
        if rr <= 8.0 or rr >= 25.0:
            thresh = 8.0 if rr <= 8.0 else 25.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "rr_threshold",
                    AlertSeverityEnum.CRITICAL,
                    f"Respiratory rate is {rr:.1f}/min (critical <=8 or >=25/min).",
                    rr,
                    thresh,
                )
            )
        elif rr <= 11.0 or rr >= 21.0:
            thresh = 11.0 if rr <= 11.0 else 21.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "rr_threshold",
                    AlertSeverityEnum.WARNING,
                    f"Respiratory rate is {rr:.1f}/min (warning 9-11 or 21-24/min).",
                    rr,
                    thresh,
                )
            )

    sys_bp = reading.get("sys_bp")
    if sys_bp is not None:
        if sys_bp <= 90.0 or sys_bp >= 220.0:
            thresh = 90.0 if sys_bp <= 90.0 else 220.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "sys_bp_threshold",
                    AlertSeverityEnum.CRITICAL,
                    f"Systolic BP is {sys_bp:.1f} mmHg (critical <=90 or >=220).",
                    sys_bp,
                    thresh,
                )
            )
        elif sys_bp <= 100.0 or sys_bp >= 180.0:
            thresh = 100.0 if sys_bp <= 100.0 else 180.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "sys_bp_threshold",
                    AlertSeverityEnum.WARNING,
                    f"Systolic BP is {sys_bp:.1f} mmHg (warning 91-100 or 180-219).",
                    sys_bp,
                    thresh,
                )
            )

    dias_bp = reading.get("dias_bp")
    if dias_bp is not None:
        if dias_bp < 40.0 or dias_bp >= 120.0:
            thresh = 40.0 if dias_bp < 40.0 else 120.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "dias_bp_threshold",
                    AlertSeverityEnum.CRITICAL,
                    f"Diastolic BP is {dias_bp:.1f} mmHg (critical <40 or >=120).",
                    dias_bp,
                    thresh,
                )
            )
        elif dias_bp < 50.0 or dias_bp >= 105.0:
            thresh = 50.0 if dias_bp < 50.0 else 105.0
            alerts.append(
                _rule_alert(
                    patient_id,
                    patient_code,
                    data_source,
                    "dias_bp_threshold",
                    AlertSeverityEnum.WARNING,
                    f"Diastolic BP is {dias_bp:.1f} mmHg (warning 40-49 or 105-119).",
                    dias_bp,
                    thresh,
                )
            )

    return alerts


def evaluate_anomaly_trigger(
    *,
    patient_id: str,
    patient_code: str,
    data_source: str,
    model_name: str,
    anomaly_score: float,
    is_anomaly: bool,
    decision_threshold: float,
    consecutive_anomalies: int = 1,
    contributing_vitals: list[str] | None = None,
) -> CandidateAlert | None:
    """Convert a real Isolation Forest anomaly result into a candidate alert."""
    if not is_anomaly:
        return None
    is_critical = consecutive_anomalies >= 2 or anomaly_score < (decision_threshold - 0.15)
    severity = AlertSeverityEnum.CRITICAL if is_critical else AlertSeverityEnum.WARNING
    vitals_note = (
        f" Top deviating: {', '.join(contributing_vitals)}." if contributing_vitals else ""
    )
    return CandidateAlert(
        patient_id=patient_id,
        patient_code=patient_code,
        data_source=data_source,
        source_type=AlertSourceTypeEnum.ANOMALY,
        rule_or_model=model_name,
        severity=severity,
        message=(
            f"Unusual multivariate vital pattern flagged (score={anomaly_score:.3f}, "
            f"threshold={decision_threshold:.3f}).{vitals_note}"
        ),
        trigger_value=round(anomaly_score, 4),
        threshold=round(decision_threshold, 4),
    )


def evaluate_model_risk_trigger(
    *,
    patient_id: str,
    patient_code: str,
    data_source: str,
    model_name: str,
    risk_score: float,
    threshold_used: float,
    previous_risk_score: float | None = None,
) -> CandidateAlert | None:
    """Convert a real supervised model risk score (XGBoost / LSTM) into a candidate alert."""
    sharp_jump = previous_risk_score is not None and (risk_score - previous_risk_score) >= 0.20
    high_thresh = min(0.95, threshold_used + 0.25)
    watch_thresh = max(0.05, threshold_used * 0.6)

    if risk_score >= high_thresh or sharp_jump:
        severity = AlertSeverityEnum.CRITICAL
        reason = (
            "rapid risk jump >= +0.20"
            if sharp_jump and risk_score < high_thresh
            else "high risk band"
        )
        thresh = high_thresh
    elif risk_score >= threshold_used:
        severity = AlertSeverityEnum.WARNING
        reason = "elevated risk above alert threshold"
        thresh = threshold_used
    elif risk_score >= watch_thresh:
        severity = AlertSeverityEnum.INFO
        reason = "watch band"
        thresh = watch_thresh
    else:
        return None

    return CandidateAlert(
        patient_id=patient_id,
        patient_code=patient_code,
        data_source=data_source,
        source_type=AlertSourceTypeEnum.MODEL_RISK,
        rule_or_model=model_name,
        severity=severity,
        message=f"Research model '{model_name}' risk score={risk_score:.2f} ({reason}).",
        trigger_value=round(risk_score, 4),
        threshold=round(thresh, 4),
    )
