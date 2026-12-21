import { render, screen } from "@testing-library/react";
import { vi } from "vitest";

// Mock Plotly in unit tests (jsdom has no WebGL/Canvas implementation).
vi.mock("plotly.js-dist-min", () => ({ default: {} }));
vi.mock("react-plotly.js/factory", () => ({
  default: () =>
    function MockPlot() {
      return <div data-testid="mock-plotly-chart" />;
    },
}));

import App from "../App.jsx";

// Stub fetch & WebSocket so the routed shell renders cleanly in jsdom without a backend.
beforeEach(() => {
  global.fetch = vi.fn().mockResolvedValue({
    ok: true,
    status: 200,
    headers: new Headers(),
    json: async () => [],
  });
  global.WebSocket = vi.fn().mockImplementation(() => ({
    readyState: 1,
    send: vi.fn(),
    close: vi.fn(),
  }));
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("MediWatch AI app shell", () => {
  it("renders persistent medical disclaimer, SIMULATED badge, and navigation", () => {
    render(<App />);
    expect(screen.getByTestId("disclaimer-banner")).toHaveTextContent(
      /Not a medical device\. Not for clinical use\./i
    );
    expect(screen.getAllByText(/SIMULATED/i).length).toBeGreaterThan(0);
    expect(screen.getByRole("link", { name: /Dashboard/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Patients/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Alerts/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Reports/i })).toBeInTheDocument();
  });
});
