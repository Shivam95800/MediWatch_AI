import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client.js";
import AlertPanel from "../components/alerts/AlertPanel.jsx";
import ModelStatusCard from "../components/common/ModelStatusCard.jsx";
import { useAppContext } from "../context/AppContext.jsx";

export default function Dashboard() {
  const { models, alerts, openAlertCount, upsertAlert, refreshSystem } = useAppContext();
  const [patients, setPatients] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .listPatients({ status: "active", limit: 12 })
      .then((res) => setPatients(res.items || []))
      .catch((err) => setError(err.message));
  }, []);

  const loadedCount = models.filter((m) => m.status === "loaded").length;

  const handleAck = async (alertId) => {
    const updated = await api.acknowledgeAlert(alertId, { acknowledged_by: "demo-user" });
    upsertAlert(updated);
  };

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Monitoring Dashboard</h1>
          <p className="page-subtitle">
            Fleet overview of synthetic demo patients and real model statuses.
          </p>
        </div>
        <button type="button" className="btn btn-secondary" onClick={refreshSystem}>
          Refresh Status
        </button>
      </div>

      {error && <div className="error-box">{error}</div>}

      <div className="grid-4" style={{ marginBottom: "1.25rem" }}>
        <div className="card">
          <div className="kpi-label">Active Patients</div>
          <div className="kpi-value">{patients.length}</div>
        </div>
        <div className="card">
          <div className="kpi-label">Open Alerts</div>
          <div className="kpi-value" style={{ color: openAlertCount > 0 ? "#b91c1c" : undefined }}>
            {openAlertCount}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Real Models Loaded</div>
          <div className="kpi-value">
            {loadedCount} / {models.length || 3}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Data Provenance</div>
          <div style={{ marginTop: "0.35rem" }}>
            <span className="badge badge-simulated">SIMULATED</span>
          </div>
        </div>
      </div>

      <h2 style={{ fontSize: "1.05rem", margin: "1rem 0 0.6rem" }}>Model Registry Status</h2>
      <div className="grid-3" style={{ marginBottom: "1.25rem" }}>
        {models.length > 0 ? (
          models.map((m) => <ModelStatusCard key={m.model_name} model={m} />)
        ) : (
          <div className="card" style={{ color: "#64748b", fontSize: "0.88rem" }}>
            Backend model registry unreachable or no models registered.
          </div>
        )}
      </div>

      <div className="grid-2">
        <div className="card">
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "0.6rem",
            }}
          >
            <strong>Active Patients</strong>
            <Link to="/patients" style={{ color: "#0f62fe", fontSize: "0.85rem" }}>
              Manage →
            </Link>
          </div>
          {patients.length === 0 ? (
            <div style={{ color: "#64748b", fontSize: "0.88rem" }}>
              No active patients yet. Register a fictional demo patient under Patients.
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Code</th>
                    <th>Name</th>
                    <th>Ward</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {patients.map((p) => (
                    <tr key={p.id}>
                      <td>
                        <code>{p.patient_code}</code>
                      </td>
                      <td>{p.full_name}</td>
                      <td>{p.ward}</td>
                      <td>
                        <Link
                          to={`/patients/${p.id}`}
                          className="btn btn-primary"
                          style={{ padding: "0.28rem 0.6rem", fontSize: "0.78rem" }}
                        >
                          Live View
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "0.6rem",
            }}
          >
            <strong>Recent Alerts</strong>
            <Link to="/alerts" style={{ color: "#0f62fe", fontSize: "0.85rem" }}>
              View all →
            </Link>
          </div>
          <AlertPanel
            alerts={alerts.slice(0, 5)}
            onAcknowledge={handleAck}
            emptyText="No active alerts right now."
          />
        </div>
      </div>
    </>
  );
}
