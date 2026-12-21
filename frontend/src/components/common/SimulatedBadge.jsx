export default function SimulatedBadge({ label = "SIMULATED DATA" }) {
  return (
    <span
      className="badge badge-simulated"
      title="Synthetic simulated data — not real patient telemetry."
    >
      ● {label}
    </span>
  );
}
