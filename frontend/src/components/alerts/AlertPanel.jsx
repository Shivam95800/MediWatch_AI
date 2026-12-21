import { formatDateTime, severityBadgeClass } from "../../utils/vitals.js";

export default function AlertPanel({ alerts, onAcknowledge, onResolve, emptyText = "No alerts." }) {
  if (!alerts || alerts.length === 0) {
    return (
      <div className="card" style={{ color: "#64748b", fontSize: "0.88rem" }}>
        {emptyText}
      </div>
    );
  }

  return (
    <div className="alert-list">
      {alerts.map((alert) => (
        <div key={alert.id} className={`alert-item severity-${alert.severity}`}>
          <div style={{ minWidth: 220, flex: 1 }}>
            <div style={{ display: "flex", gap: "0.4rem", alignItems: "center", flexWrap: "wrap" }}>
              <span className={severityBadgeClass(alert.severity)}>{alert.severity}</span>
              <span className="badge badge-muted">{alert.source_type}</span>
              <span className="badge badge-simulated">{alert.data_source || "simulated"}</span>
              <strong>{alert.patient_code}</strong>
              {alert.occurrence_count > 1 && (
                <span className="badge badge-muted">×{alert.occurrence_count}</span>
              )}
            </div>
            <div style={{ marginTop: "0.35rem", fontSize: "0.9rem" }}>{alert.message}</div>
            <div style={{ marginTop: "0.2rem", fontSize: "0.78rem", color: "#64748b" }}>
              Triggered: {formatDateTime(alert.triggered_at)} · Status:{" "}
              <strong>{alert.status}</strong>
              {alert.acknowledged_by ? ` (acked by ${alert.acknowledged_by})` : ""}
            </div>
          </div>
          <div style={{ display: "flex", gap: "0.4rem", alignItems: "center" }}>
            {alert.status === "open" && onAcknowledge && (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => onAcknowledge(alert.id)}
              >
                Acknowledge
              </button>
            )}
            {alert.status !== "resolved" && onResolve && (
              <button type="button" className="btn btn-primary" onClick={() => onResolve(alert.id)}>
                Resolve
              </button>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}
