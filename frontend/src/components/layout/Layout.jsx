import { NavLink } from "react-router-dom";
import { useAppContext } from "../../context/AppContext.jsx";
import DisclaimerBanner from "../common/DisclaimerBanner.jsx";
import SimulatedBadge from "../common/SimulatedBadge.jsx";

export default function Layout({ children }) {
  const { health, openAlertCount, alertsWsStatus } = useAppContext();
  const dbOk = health?.database === "connected";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          MediWatch <span>AI</span>
        </div>
        <nav className="nav-list" aria-label="Primary navigation">
          <NavLink to="/" end className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}>
            Dashboard
          </NavLink>
          <NavLink
            to="/patients"
            className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
          >
            Patients
          </NavLink>
          <NavLink
            to="/alerts"
            className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
          >
            <span>Alerts</span>
            {openAlertCount > 0 && <span className="badge badge-critical">{openAlertCount}</span>}
          </NavLink>
          <NavLink
            to="/reports"
            className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
          >
            Reports
          </NavLink>
        </nav>
      </aside>

      <div className="main-area">
        <DisclaimerBanner />
        <header className="topbar">
          <div style={{ fontSize: "0.9rem", color: "#475569" }}>
            Real-Time Patient Health Monitoring (Research Prototype)
          </div>
          <div className="topbar-meta">
            <SimulatedBadge />
            <span className={dbOk ? "badge badge-ok" : "badge badge-warning"}>
              DB: {health ? health.database : "offline"}
            </span>
            <span
              className={alertsWsStatus === "connected" ? "badge badge-ok" : "badge badge-muted"}
            >
              WS: {alertsWsStatus}
            </span>
          </div>
        </header>
        <main className="content">{children}</main>
      </div>
    </div>
  );
}
