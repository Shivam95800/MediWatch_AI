import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client.js";
import PatientForm from "../components/patients/PatientForm.jsx";

export default function Patients() {
  const [patients, setPatients] = useState([]);
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("active");
  const [showCreate, setShowCreate] = useState(false);
  const [editing, setEditing] = useState(null);
  const [error, setError] = useState("");

  const loadPatients = useCallback(async () => {
    setError("");
    try {
      const res = await api.listPatients({ status: statusFilter, q: search, limit: 50 });
      setPatients(res.items || []);
    } catch (err) {
      setError(err.message);
    }
  }, [statusFilter, search]);

  useEffect(() => {
    loadPatients();
  }, [loadPatients]);

  const handleCreate = async (payload) => {
    await api.createPatient(payload);
    setShowCreate(false);
    await loadPatients();
  };

  const handleUpdate = async (payload) => {
    await api.updatePatient(editing.id, payload);
    setEditing(null);
    await loadPatients();
  };

  const handleArchive = async (patientId) => {
    if (!window.confirm("Archive this patient record? Historical vitals remain preserved.")) return;
    try {
      await api.archivePatient(patientId);
      await loadPatients();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Patients</h1>
          <p className="page-subtitle">Manage fictional/synthetic demo patients (CRUD).</p>
        </div>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => {
            setEditing(null);
            setShowCreate((v) => !v);
          }}
        >
          {showCreate ? "Close Form" : "+ Register Patient"}
        </button>
      </div>

      {error && <div className="error-box">{error}</div>}
      {showCreate && (
        <PatientForm
          onSubmit={handleCreate}
          onCancel={() => setShowCreate(false)}
          submitLabel="Register Patient"
        />
      )}
      {editing && (
        <PatientForm
          initialValues={editing}
          onSubmit={handleUpdate}
          onCancel={() => setEditing(null)}
          submitLabel="Update Patient"
        />
      )}

      <div
        className="card"
        style={{ marginBottom: "1rem", display: "flex", gap: "0.75rem", flexWrap: "wrap" }}
      >
        <input
          placeholder="Search code or name..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          style={{ flex: 1, minWidth: 220 }}
        />
        <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="active">Active</option>
          <option value="discharged">Discharged</option>
          <option value="archived">Archived</option>
          <option value="">All Statuses</option>
        </select>
      </div>

      <div className="card table-wrap">
        {patients.length === 0 ? (
          <div style={{ color: "#64748b", fontSize: "0.88rem" }}>No matching patients found.</div>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Code</th>
                <th>Name</th>
                <th>Age / Sex</th>
                <th>Ward / Bed</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {patients.map((p) => (
                <tr key={p.id}>
                  <td>
                    <code>{p.patient_code}</code>
                  </td>
                  <td>{p.full_name}</td>
                  <td>
                    {p.age} / {p.sex}
                  </td>
                  <td>
                    {p.ward}
                    {p.bed ? ` · ${p.bed}` : ""}
                  </td>
                  <td>
                    <span
                      className={p.status === "active" ? "badge badge-ok" : "badge badge-muted"}
                    >
                      {p.status}
                    </span>
                  </td>
                  <td style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
                    <Link
                      to={`/patients/${p.id}`}
                      className="btn btn-primary"
                      style={{ padding: "0.3rem 0.6rem", fontSize: "0.78rem" }}
                    >
                      Monitor
                    </Link>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      style={{ padding: "0.3rem 0.6rem", fontSize: "0.78rem" }}
                      onClick={() => {
                        setShowCreate(false);
                        setEditing(p);
                      }}
                    >
                      Edit
                    </button>
                    {p.status !== "archived" && (
                      <button
                        type="button"
                        className="btn btn-danger"
                        style={{ padding: "0.3rem 0.6rem", fontSize: "0.78rem" }}
                        onClick={() => handleArchive(p.id)}
                      >
                        Archive
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
