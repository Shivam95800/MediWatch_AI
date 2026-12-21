import { useCallback, useEffect, useState } from "react";
import { api } from "../../api/client.js";

const SCENARIOS = [
  { value: "stable", label: "Stable" },
  { value: "gradual_deterioration", label: "Gradual Deterioration" },
  { value: "sudden_event", label: "Sudden Event" },
];

export default function SimulatorControlCard({ patientId }) {
  const [enabled, setEnabled] = useState(null);
  const [session, setSession] = useState(null);
  const [scenario, setScenario] = useState("stable");
  const [intervalSec, setIntervalSec] = useState("2");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const syncStatus = useCallback(async () => {
    try {
      const res = await api.getSimulatorStatus();
      setEnabled(Boolean(res.enabled));
      const match = (res.sessions || []).find((s) => s.patient_id === patientId) || null;
      setSession(match);
      if (match?.scenario) setScenario(match.scenario);
    } catch {
      setEnabled(false);
    }
  }, [patientId]);

  useEffect(() => {
    syncStatus();
  }, [syncStatus]);

  const sendControl = async (action) => {
    setBusy(true);
    setError("");
    try {
      const res = await api.controlSimulator({
        patient_id: patientId,
        action,
        scenario,
        interval_seconds: Number(intervalSec) || 2.0,
        total_steps: 120,
      });
      const match = (res.sessions || []).find((s) => s.patient_id === patientId) || null;
      setSession(match);
    } catch (err) {
      setError(err.message || "Simulator control failed.");
    } finally {
      setBusy(false);
    }
  };

  if (enabled === null) return null;

  return (
    <div className="card" style={{ marginBottom: "1.15rem" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.6rem",
          marginBottom: "0.6rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <strong>In-App Vitals Simulator Control</strong>
          <span className="badge badge-simulated">SIMULATED</span>
          {session?.running && (
            <span className="badge badge-ok">
              Running: {session.scenario} ({session.ticks_emitted}/{session.total_steps})
            </span>
          )}
        </div>
        <button
          type="button"
          className="btn btn-secondary"
          style={{ padding: "0.28rem 0.65rem", fontSize: "0.78rem" }}
          onClick={syncStatus}
        >
          Refresh
        </button>
      </div>

      {!enabled ? (
        <div className="notice-box" style={{ fontSize: "0.84rem" }}>
          Simulator control API is disabled on the backend (<code>ENABLE_SIMULATOR_API=false</code>
          ). Set <code>ENABLE_SIMULATOR_API=true</code> in <code>.env</code> and restart the backend
          to control streams from the UI, or run <code>scripts/run_simulator.py</code> directly.
        </div>
      ) : (
        <>
          {error && <div className="error-box">{error}</div>}
          <div
            style={{
              display: "flex",
              gap: "0.65rem",
              flexWrap: "wrap",
              alignItems: "flex-end",
            }}
          >
            <label className="field" style={{ minWidth: 190 }}>
              Scenario
              <select value={scenario} onChange={(e) => setScenario(e.target.value)}>
                {SCENARIOS.map((s) => (
                  <option key={s.value} value={s.value}>
                    {s.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field" style={{ width: 110 }}>
              Interval (s)
              <select value={intervalSec} onChange={(e) => setIntervalSec(e.target.value)}>
                <option value="1">1s</option>
                <option value="2">2s</option>
                <option value="5">5s</option>
              </select>
            </label>
            <button
              type="button"
              className="btn btn-primary"
              disabled={busy}
              onClick={() => sendControl(session?.running ? "switch" : "start")}
            >
              {busy ? "Working..." : session?.running ? "Switch Scenario" : "Start Stream"}
            </button>
            {session?.running && (
              <button
                type="button"
                className="btn btn-danger"
                disabled={busy}
                onClick={() => sendControl("stop")}
              >
                Stop Stream
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
}
