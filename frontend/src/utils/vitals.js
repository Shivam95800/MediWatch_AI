export const DISCLAIMER_TEXT =
  "Educational/research prototype. Not a medical device. Not for clinical use.";

export const VITAL_META = [
  { key: "hr", label: "Heart Rate", unit: "bpm", color: "#dc2626", range: "60–99" },
  { key: "spo2", label: "SpO₂", unit: "%", color: "#0f62fe", range: "95–100" },
  { key: "temp_c", label: "Temperature", unit: "°C", color: "#d97706", range: "36.1–38.0" },
  { key: "rr", label: "Resp. Rate", unit: "/min", color: "#7c3aed", range: "12–20" },
  { key: "sys_bp", label: "Systolic BP", unit: "mmHg", color: "#0891b2", range: "101–179" },
  { key: "dias_bp", label: "Diastolic BP", unit: "mmHg", color: "#0d9488", range: "50–104" },
];

export function formatTime(isoString) {
  if (!isoString) return "—";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function formatDateTime(isoString) {
  if (!isoString) return "—";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString();
}

export function severityBadgeClass(severity) {
  if (severity === "critical") return "badge badge-critical";
  if (severity === "warning") return "badge badge-warning";
  return "badge badge-info";
}
