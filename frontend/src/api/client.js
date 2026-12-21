const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api/v1";

export class ApiError extends Error {
  constructor(
    message,
    { status = 0, code = "network_error", details = {}, requestId = null } = {}
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }
}

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });

  if (!res.ok) {
    let payload = null;
    try {
      payload = await res.json();
    } catch {
      payload = null;
    }
    const err = payload?.error;
    throw new ApiError(err?.message || `Request failed with HTTP ${res.status}`, {
      status: res.status,
      code: err?.code || `http_${res.status}`,
      details: err?.details || {},
      requestId: err?.request_id || res.headers.get("X-Request-ID"),
    });
  }

  if (res.status === 204) return null;
  return res.json();
}

export const api = {
  baseUrl: API_BASE,
  getHealth: () => request("/health"),
  getModels: () => request("/models"),

  listPatients: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    const suffix = qs.toString() ? `?${qs}` : "";
    return request(`/patients${suffix}`);
  },
  getPatient: (patientId) => request(`/patients/${patientId}`),
  createPatient: (body) => request("/patients", { method: "POST", body: JSON.stringify(body) }),
  updatePatient: (patientId, body) =>
    request(`/patients/${patientId}`, { method: "PATCH", body: JSON.stringify(body) }),
  archivePatient: (patientId) => request(`/patients/${patientId}`, { method: "DELETE" }),

  getPatientVitals: (patientId, limit = 120) =>
    request(`/patients/${patientId}/vitals?limit=${limit}`),
  ingestVital: (body) => request("/vitals", { method: "POST", body: JSON.stringify(body) }),

  predictOutcome: (patientId, modelName = "xgboost_outcome") =>
    request(`/patients/${patientId}/predict?model_name=${encodeURIComponent(modelName)}`, {
      method: "POST",
    }),
  detectAnomaly: (patientId) => request(`/patients/${patientId}/anomaly`, { method: "POST" }),

  listAlerts: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    const suffix = qs.toString() ? `?${qs}` : "";
    return request(`/alerts${suffix}`);
  },
  acknowledgeAlert: (alertId, body) =>
    request(`/alerts/${alertId}/acknowledge`, { method: "POST", body: JSON.stringify(body) }),
  resolveAlert: (alertId, body) =>
    request(`/alerts/${alertId}/resolve`, { method: "POST", body: JSON.stringify(body) }),

  getPatientReportSummary: (patientId, params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    const suffix = qs.toString() ? `?${qs}` : "";
    return request(`/reports/patients/${patientId}/summary${suffix}`);
  },
  getReportExportUrl: (patientId, format = "csv", params = {}) => {
    const qs = new URLSearchParams({ format });
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    return `${API_BASE}/reports/patients/${patientId}/export?${qs}`;
  },

  getSimulatorStatus: () => request("/simulator/status"),
  controlSimulator: (body) =>
    request("/simulator/control", { method: "POST", body: JSON.stringify(body) }),
};
