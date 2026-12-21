import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client.js";
import AlertPanel from "../components/alerts/AlertPanel.jsx";
import VitalsChart from "../components/charts/VitalsChart.jsx";
import SimulatedBadge from "../components/common/SimulatedBadge.jsx";
import SimulatorControlCard from "../components/patients/SimulatorControlCard.jsx";
import { usePatientStream } from "../hooks/usePatientStream.js";
import { VITAL_META, formatTime } from "../utils/vitals.js";

export default function PatientDetail() {
  const { patientId } = useParams();
  const [patient, setPatient] = useState(null);
  const [error, setError] = useState("");
  const [inferenceResult, setInferenceResult] = useState(null);
  const [inferenceError, setInferenceError] = useState(null);
  const [runningModel, setRunningModel] = useState("");

  const { vitals, alerts, setAlerts, status: wsStatus, dataSource } = usePatientStream(patientId);

  useEffect(() => {
    api
      .getPatient(patientId)
      .then(setPatient)
      .catch((err) => setError(err.message));
    api
      .listAlerts({ patient_id: patientId, limit: 25 })
      .then((rows) => setAlerts(Array.isArray(rows) ? rows : []))
      .catch(() => {});
  }, [patientId, setAlerts]);

  const latest = vitals.length > 0 ? vitals[vitals.length - 1] : null;

  const runPrediction = async (modelName) => {
    setRunningModel(modelName);
    setInferenceError(null);
    setInferenceResult(null);
    try {
      const res =
        modelName === "isolation_forest_vitals"
          ? await api.detectAnomaly(patientId)
          : await api.predictOutcome(patientId, modelName);
      setInferenceResult({ modelName, data: res });
    } catch (err) {
      setInferenceError({
        modelName,
        code: err.code,
        status: err.status,
        message: err.message,
      });
    } finally {
      setRunningModel("");
    }
  };

  const handleAck = async (alertId) => {
    const updated = await api.acknowledgeAlert(alertId, { acknowledged_by: "demo-user" });
    setAlerts((prev) => prev.map((a) => (a.id === updated.id ? updated : a)));
  };

  const handleResolve = async (alertId) => {
    const updated = await api.resolveAlert(alertId, { resolved_by: "demo-user" });
    setAlerts((prev) => prev.map((a) => (a.id === updated.id ? updated : a)));
  };

  return (
    <>
      <div className="page-header">
        <div>
          <Link to="/patients" style={{ fontSize: "0.82rem", color: "#0f62fe" }}>
            ← Back to Patients
          </Link>
          <h1 className="page-title" style={{ marginTop: "0.2rem" }}>
            {patient ? `${patient.full_name} (${patient.patient_code})` : "Patient Monitor"}
          </h1>
          <p className="page-subtitle">
            {patient
              ? `Age ${patient.age} · Sex ${patient.sex} · ${patient.ward}${patient.bed ? ` · ${patient.bed}` : ""}`
              : "Loading patient metadata..."}
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
          <SimulatedBadge label={dataSource.toUpperCase()} />
          <span className={wsStatus === "connected" ? "badge badge-ok" : "badge badge-warning"}>
            Stream: {wsStatus}
          </span>
          {latest && (
            <span className="badge badge-muted">Last tick: {formatTime(latest.timestamp)}</span>
          )}
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}

      <SimulatorControlCard patientId={patientId} />

      <div className="vital-grid" style={{ marginBottom: "1.15rem" }}>
        {VITAL_META.map((meta) => {
          const val = latest?.[meta.key];
          return (
            <div key={meta.key} className="vital-tile">
              <div className="kpi-label">{meta.label}</div>
              <div style={{ fontSize: "1.45rem", fontWeight: 700, color: meta.color }}>
                {val !== null && val !== undefined ? val : "—"}
              </div>
              <div className="vital-unit">
                {meta.unit} · ref {meta.range}
              </div>
            </div>
          );
        })}
      </div>

      <div className="card" style={{ marginBottom: "1.15rem" }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "0.75rem",
            flexWrap: "wrap",
            marginBottom: "0.65rem",
          }}
        >
          <div>
            <strong>On-Demand Research Model Inference</strong>
            <div style={{ fontSize: "0.78rem", color: "#64748b" }}>
              Calls real trained artifacts only — truthfully shows 503 if unloaded or 422 during
              warm-up.
            </div>
          </div>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={Boolean(runningModel)}
              onClick={() => runPrediction("xgboost_outcome")}
            >
              {runningModel === "xgboost_outcome" ? "Running..." : "XGBoost Risk"}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={Boolean(runningModel)}
              onClick={() => runPrediction("lstm_temporal")}
            >
              {runningModel === "lstm_temporal" ? "Running..." : "LSTM Temporal"}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={Boolean(runningModel)}
              onClick={() => runPrediction("isolation_forest_vitals")}
            >
              {runningModel === "isolation_forest_vitals" ? "Running..." : "Check Anomaly"}
            </button>
          </div>
        </div>

        {inferenceError && (
          <div className="error-box" style={{ marginBottom: 0 }}>
            <strong>
              {inferenceError.modelName} ({inferenceError.status} {inferenceError.code}):
            </strong>{" "}
            {inferenceError.message}
          </div>
        )}
        {inferenceResult && (
          <div className="notice-box">
            <div>
              <strong>{inferenceResult.modelName}</strong> (v
              {inferenceResult.data.model_version}):{" "}
              {inferenceResult.modelName === "isolation_forest_vitals" ? (
                <>
                  anomaly_score=<strong>{inferenceResult.data.anomaly_score}</strong>, flagged=
                  <strong>{String(inferenceResult.data.is_anomaly)}</strong>
                  {inferenceResult.data.contributing_vitals?.length > 0 &&
                    ` (deviating: ${inferenceResult.data.contributing_vitals.join(", ")})`}
                </>
              ) : (
                <>
                  risk_score=<strong>{inferenceResult.data.risk_score}</strong> (band:{" "}
                  <strong>{inferenceResult.data.risk_band}</strong>)
                </>
              )}
            </div>
            {inferenceResult.data.explanation?.top_contributors?.length > 0 && (
              <div style={{ marginTop: "0.65rem" }}>
                <div style={{ fontSize: "0.78rem", fontWeight: 700, marginBottom: "0.35rem" }}>
                  Top Contributors ({inferenceResult.data.explanation.method}):
                </div>
                <div style={{ display: "grid", gap: "0.3rem" }}>
                  {inferenceResult.data.explanation.top_contributors.map((item) => {
                    const maxImpact = Math.max(
                      0.01,
                      ...inferenceResult.data.explanation.top_contributors.map((c) =>
                        Math.abs(c.impact)
                      )
                    );
                    const widthPct = Math.min(100, (Math.abs(item.impact) / maxImpact) * 100);
                    const pushesUp = item.impact >= 0;
                    return (
                      <div
                        key={item.feature}
                        style={{
                          display: "grid",
                          gridTemplateColumns: "minmax(130px, 190px) 1fr 78px",
                          gap: "0.5rem",
                          alignItems: "center",
                          fontSize: "0.8rem",
                        }}
                      >
                        <code title={`value=${item.value ?? "null"}`}>
                          {item.feature} ({item.value ?? "—"})
                        </code>
                        <div
                          style={{
                            height: 10,
                            background: "rgba(15, 23, 42, 0.08)",
                            borderRadius: 999,
                            overflow: "hidden",
                          }}
                        >
                          <div
                            style={{
                              height: "100%",
                              width: `${widthPct}%`,
                              background: pushesUp ? "#dc2626" : "#0f62fe",
                              borderRadius: 999,
                            }}
                          />
                        </div>
                        <span
                          style={{
                            textAlign: "right",
                            fontVariantNumeric: "tabular-nums",
                            color: pushesUp ? "#b91c1c" : "#0b4db8",
                            fontWeight: 600,
                          }}
                        >
                          {pushesUp ? "+" : ""}
                          {item.impact.toFixed(4)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      <div className="grid-2" style={{ marginBottom: "1.15rem" }}>
        <VitalsChart
          title="Heart Rate & Respiratory Rate"
          vitals={vitals}
          series={[VITAL_META[0], VITAL_META[3]]}
        />
        <VitalsChart
          title="SpO₂ & Temperature"
          vitals={vitals}
          series={[VITAL_META[1], VITAL_META[2]]}
        />
      </div>
      <div style={{ marginBottom: "1.25rem" }}>
        <VitalsChart
          title="Blood Pressure (Systolic / Diastolic)"
          vitals={vitals}
          series={[VITAL_META[4], VITAL_META[5]]}
        />
      </div>

      <h2 style={{ fontSize: "1.05rem", margin: "0 0 0.6rem" }}>Patient Alerts</h2>
      <AlertPanel
        alerts={alerts}
        onAcknowledge={handleAck}
        onResolve={handleResolve}
        emptyText="No alerts recorded for this patient yet."
      />
    </>
  );
}
