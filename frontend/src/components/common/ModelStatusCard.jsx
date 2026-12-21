export default function ModelStatusCard({ model }) {
  const isLoaded = model.status === "loaded";
  const badgeClass = isLoaded
    ? "badge badge-ok"
    : model.status === "error"
      ? "badge badge-critical"
      : "badge badge-muted";

  return (
    <div className="card">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.5rem",
          marginBottom: "0.45rem",
        }}
      >
        <strong style={{ fontSize: "0.95rem" }}>{model.model_name}</strong>
        <span className={badgeClass}>{model.status}</span>
      </div>
      <div style={{ fontSize: "0.82rem", color: "#475569", marginBottom: "0.4rem" }}>
        Task: {model.task}
      </div>
      {isLoaded ? (
        <div style={{ fontSize: "0.82rem", display: "grid", gap: "0.2rem" }}>
          <div>
            Version: <code>{model.version}</code>
          </div>
          {model.training_dataset && <div>Dataset: {model.training_dataset}</div>}
          {model.metrics?.auroc !== undefined && model.metrics?.auroc !== null && (
            <div>
              Test AUROC: <strong>{model.metrics.auroc}</strong>
            </div>
          )}
        </div>
      ) : (
        <div style={{ fontSize: "0.8rem", color: "#64748b" }}>
          {model.reason || "No trained artifact loaded. API truthfully returns 503."}
        </div>
      )}
    </div>
  );
}
