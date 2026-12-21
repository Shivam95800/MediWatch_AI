import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client.js";
import AlertPanel from "../components/alerts/AlertPanel.jsx";
import { useAppContext } from "../context/AppContext.jsx";

export default function Alerts() {
  const { alerts, setAlerts, upsertAlert } = useAppContext();
  const [statusFilter, setStatusFilter] = useState("");
  const [severityFilter, setSeverityFilter] = useState("");
  const [error, setError] = useState("");

  const loadAlerts = useCallback(async () => {
    setError("");
    try {
      const rows = await api.listAlerts({
        status: statusFilter,
        severity: severityFilter,
        limit: 100,
      });
      setAlerts(Array.isArray(rows) ? rows : []);
    } catch (err) {
      setError(err.message);
    }
  }, [statusFilter, severityFilter, setAlerts]);

  useEffect(() => {
    loadAlerts();
  }, [loadAlerts]);

  const handleAck = async (alertId) => {
    const updated = await api.acknowledgeAlert(alertId, { acknowledged_by: "demo-user" });
    upsertAlert(updated);
  };

  const handleResolve = async (alertId) => {
    const updated = await api.resolveAlert(alertId, { resolved_by: "demo-user" });
    upsertAlert(updated);
  };

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Alerts & Notifications</h1>
          <p className="page-subtitle">
            Rule-based thresholds, anomaly flags, and model-risk triggers with cooldown
            deduplication.
          </p>
        </div>
        <button type="button" className="btn btn-secondary" onClick={loadAlerts}>
          Refresh
        </button>
      </div>

      {error && <div className="error-box">{error}</div>}

      <div
        className="card"
        style={{ marginBottom: "1rem", display: "flex", gap: "0.75rem", flexWrap: "wrap" }}
      >
        <select value={severityFilter} onChange={(e) => setSeverityFilter(e.target.value)}>
          <option value="">All Severities</option>
          <option value="critical">Critical</option>
          <option value="warning">Warning</option>
          <option value="info">Info</option>
        </select>
        <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="">All Statuses</option>
          <option value="open">Open</option>
          <option value="acknowledged">Acknowledged</option>
          <option value="resolved">Resolved</option>
        </select>
      </div>

      <AlertPanel
        alerts={alerts}
        onAcknowledge={handleAck}
        onResolve={handleResolve}
        emptyText="No alerts match the selected filters."
      />
    </>
  );
}
