import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";

const Plot = createPlotlyComponent(Plotly);

export default function VitalsChart({ title, vitals, series, height = 270 }) {
  const timestamps = vitals.map((v) => v.timestamp);

  if (vitals.length === 0) {
    return (
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.5rem" }}>
          <strong>{title}</strong>
          <span className="badge badge-simulated">SIMULATED</span>
        </div>
        <div
          style={{
            height: height - 40,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: "#64748b",
            fontSize: "0.88rem",
            background: "#f8fafc",
            borderRadius: 8,
          }}
        >
          Waiting for simulated vital readings...
        </div>
      </div>
    );
  }

  const traces = series.map((s) => ({
    x: timestamps,
    y: vitals.map((v) => v[s.key] ?? null),
    name: `${s.label} (${s.unit})`,
    type: "scatter",
    mode: "lines+markers",
    line: { color: s.color, width: 2 },
    marker: { size: 4 },
    connectgaps: false,
  }));

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.35rem" }}>
        <strong>{title}</strong>
        <span className="badge badge-simulated">SIMULATED</span>
      </div>
      <Plot
        data={traces}
        layout={{
          autosize: true,
          height,
          margin: { l: 46, r: 16, t: 14, b: 36 },
          legend: { orientation: "h", y: -0.22 },
          xaxis: { type: "date", showgrid: true, gridcolor: "#e2e8f0" },
          yaxis: { showgrid: true, gridcolor: "#e2e8f0" },
          paper_bgcolor: "transparent",
          plot_bgcolor: "transparent",
          annotations: [
            {
              text: "SIMULATED",
              xref: "paper",
              yref: "paper",
              x: 0.99,
              y: 0.96,
              showarrow: false,
              font: { size: 10, color: "#7c3aed" },
              opacity: 0.55,
            },
          ],
        }}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: "100%" }}
      />
    </div>
  );
}
