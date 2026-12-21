import { useEffect, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import { api } from "../api/client.js";
import VitalsChart from "../components/charts/VitalsChart.jsx";
import SimulatedBadge from "../components/common/SimulatedBadge.jsx";
import { VITAL_META, formatDateTime } from "../utils/vitals.js";

const Plot = createPlotlyComponent(Plotly);

export default function Reports() {
  const [patients, setPatients] = useState([]);
  const [patientId, setPatientId] = useState("");
  const [fromDate, setFromDate] = useState("");
  const [toDate, setToDate] = useState("");
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .listPatients({ limit: 100 })
      .then((res) => {
        const items = res.items || [];
        setPatients(items);
        if (items.length > 0) setPatientId(items[0].id);
      })
      .catch((err) => setError(err.message));
  }, []);

  const dateParams = () => ({
    from: fromDate ? new Date(fromDate).toISOString() : undefined,
    to: toDate ? new Date(toDate).toISOString() : undefined,
  });

  const generateReport = async () => {
    if (!patientId) return;
    setLoading(true);
    setError("");
    try {
      const summary = await api.getPatientReportSummary(patientId, dateParams());
      setReport(summary);
    } catch (err) {
      setError(err.message || "Failed to generate report.");
      setReport(null);
    } finally {
      setLoading(false);
    }
  };

  const alertCounts = report?.alert_counts_by_severity || { info: 0, warning: 0, critical: 0 };

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">History & Graphical Reports</h1>
          <p className="page-subtitle">
            Generate auditable patient summaries with Plotly trends and CSV/JSON exports.
          </p>
        </div>
        {report && (
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <a
              className="btn btn-primary"
              href={api.getReportExportUrl(patientId, "csv", dateParams())}
              download
            >
              Export CSV
            </a>
            <a
              className="btn btn-secondary"
              href={api.getReportExportUrl(patientId, "json", dateParams())}
              download
            >
              Export JSON
            </a>
            <button type="button" className="btn btn-secondary" onClick={() => window.print()}>
              Print View
            </button>
          </div>
        )}
      </div>

      {error && <div className="error-box">{error}</div>}

      <div
        className="card"
        style={{
          display: "flex",
          gap: "0.75rem",
          flexWrap: "wrap",
          alignItems: "flex-end",
          marginBottom: "1.15rem",
        }}
      >
        <label className="field" style={{ minWidth: 220, flex: 1 }}>
          Patient
          <select value={patientId} onChange={(e) => setPatientId(e.target.value)}>
            {patients.length === 0 && <option value="">No patients available</option>}
            {patients.map((p) => (
              <option key={p.id} value={p.id}>
                {p.patient_code} — {p.full_name}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          From (optional)
          <input
            type="datetime-local"
            value={fromDate}
            onChange={(e) => setFromDate(e.target.value)}
          />
        </label>
        <label className="field">
          To (optional)
          <input type="datetime-local" value={toDate} onChange={(e) => setToDate(e.target.value)} />
        </label>
        <button
          type="button"
          className="btn btn-primary"
          disabled={!patientId || loading}
          onClick={generateReport}
        >
          {loading ? "Generating..." : "Generate Report"}
        </button>
      </div>

      {!report ? (
        <div className="card" style={{ color: "#64748b", fontSize: "0.9rem" }}>
          Select a patient and click <strong>Generate Report</strong> to load statistics, charts,
          and downloadable exports.
        </div>
      ) : (
        <>
          <div
            className="notice-box"
            style={{
              marginBottom: "1rem",
              display: "flex",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: "0.5rem",
            }}
          >
            <span>
              <strong>{report.patient_code}</strong> ({report.patient_name}) · Generated{" "}
              {formatDateTime(report.generated_at)} · <em>{report.disclaimer}</em>
            </span>
            <SimulatedBadge label={report.data_source.toUpperCase()} />
          </div>

          <div className="grid-4" style={{ marginBottom: "1.15rem" }}>
            <div className="card">
              <div className="kpi-label">Total Readings</div>
              <div className="kpi-value">{report.total_readings}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Critical Alerts</div>
              <div className="kpi-value" style={{ color: "#b91c1c" }}>
                {alertCounts.critical || 0}
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">Anomalies Flagged</div>
              <div className="kpi-value">{report.anomaly_count}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Predictions Logged</div>
              <div className="kpi-value">{report.prediction_count}</div>
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: "1.15rem" }}>
            <VitalsChart
              title="Historical HR & SpO₂ Trend"
              vitals={report.vitals || []}
              series={[VITAL_META[0], VITAL_META[1]]}
            />
            <div className="card">
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  marginBottom: "0.35rem",
                }}
              >
                <strong>Alerts by Severity</strong>
                <span className="badge badge-simulated">SIMULATED</span>
              </div>
              <Plot
                data={[
                  {
                    x: ["info", "warning", "critical"],
                    y: [alertCounts.info || 0, alertCounts.warning || 0, alertCounts.critical || 0],
                    type: "bar",
                    marker: { color: ["#0f62fe", "#f0b429", "#ef4444"] },
                  },
                ]}
                layout={{
                  autosize: true,
                  height: 270,
                  margin: { l: 42, r: 16, t: 14, b: 36 },
                  paper_bgcolor: "transparent",
                  plot_bgcolor: "transparent",
                  yaxis: { dtick: 1 },
                }}
                config={{ responsive: true, displayModeBar: false }}
                style={{ width: "100%" }}
              />
            </div>
          </div>

          <div className="card table-wrap">
            <h2 style={{ fontSize: "1.02rem", margin: "0 0 0.65rem" }}>Vital Statistics Summary</h2>
            <table>
              <thead>
                <tr>
                  <th>Vital</th>
                  <th>Count</th>
                  <th>Min</th>
                  <th>Mean</th>
                  <th>P95</th>
                  <th>Max</th>
                </tr>
              </thead>
              <tbody>
                {(report.vital_stats || []).map((row) => (
                  <tr key={row.vital}>
                    <td>
                      <code>{row.vital}</code>
                    </td>
                    <td>{row.count}</td>
                    <td>{row.min ?? "—"}</td>
                    <td>{row.mean ?? "—"}</td>
                    <td>{row.p95 ?? "—"}</td>
                    <td>{row.max ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
