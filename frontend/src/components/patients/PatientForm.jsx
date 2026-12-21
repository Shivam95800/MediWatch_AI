import { useState } from "react";

const INITIAL = {
  patient_code: "",
  full_name: "",
  age: "",
  sex: "F",
  ward: "Demo-ICU-A",
  bed: "",
  baseline_notes: "",
};

export default function PatientForm({ initialValues, onSubmit, onCancel, submitLabel = "Save" }) {
  const isEdit = Boolean(initialValues?.id);
  const [form, setForm] = useState(
    initialValues
      ? {
          patient_code: initialValues.patient_code || "",
          full_name: initialValues.full_name || "",
          age: String(initialValues.age ?? ""),
          sex: initialValues.sex || "F",
          ward: initialValues.ward || "Demo-ICU-A",
          bed: initialValues.bed || "",
          baseline_notes: initialValues.baseline_notes || "",
        }
      : INITIAL
  );
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setForm((prev) => ({ ...prev, [name]: value }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    const ageNum = Number(form.age);
    if (!Number.isInteger(ageNum) || ageNum < 0 || ageNum > 130) {
      setError("Age must be a whole number between 0 and 130.");
      return;
    }

    const payload = isEdit
      ? {
          full_name: form.full_name.trim(),
          age: ageNum,
          sex: form.sex,
          ward: form.ward.trim(),
          bed: form.bed.trim() || null,
          baseline_notes: form.baseline_notes.trim() || null,
        }
      : {
          patient_code: form.patient_code.trim().toUpperCase(),
          full_name: form.full_name.trim(),
          age: ageNum,
          sex: form.sex,
          ward: form.ward.trim(),
          bed: form.bed.trim() || null,
          baseline_notes: form.baseline_notes.trim() || null,
          is_synthetic: true,
        };

    setSubmitting(true);
    try {
      await onSubmit(payload);
    } catch (err) {
      setError(err.message || "Failed to save patient.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form className="card" onSubmit={handleSubmit} style={{ marginBottom: "1rem" }}>
      <div className="notice-box" style={{ marginBottom: "0.75rem" }}>
        Use <strong>fictional/synthetic demo details only</strong>. Do not enter real patient data.
      </div>
      {error && <div className="error-box">{error}</div>}
      <div className="form-grid">
        {!isEdit && (
          <label className="field">
            Patient Code *
            <input
              name="patient_code"
              value={form.patient_code}
              onChange={handleChange}
              placeholder="DEMO-0001"
              required
              minLength={3}
              maxLength={32}
            />
          </label>
        )}
        <label className="field">
          Full Name (Fictional) *
          <input
            name="full_name"
            value={form.full_name}
            onChange={handleChange}
            placeholder="Alex Morgan"
            required
            minLength={2}
          />
        </label>
        <label className="field">
          Age *
          <input
            name="age"
            type="number"
            min="0"
            max="130"
            value={form.age}
            onChange={handleChange}
            required
          />
        </label>
        <label className="field">
          Sex *
          <select name="sex" value={form.sex} onChange={handleChange}>
            <option value="F">Female (F)</option>
            <option value="M">Male (M)</option>
            <option value="O">Other (O)</option>
            <option value="U">Unknown (U)</option>
          </select>
        </label>
        <label className="field">
          Ward
          <input name="ward" value={form.ward} onChange={handleChange} />
        </label>
        <label className="field">
          Bed
          <input name="bed" value={form.bed} onChange={handleChange} placeholder="Bed-01" />
        </label>
      </div>
      <label className="field" style={{ marginTop: "0.75rem" }}>
        Baseline Notes
        <textarea
          name="baseline_notes"
          rows={2}
          value={form.baseline_notes}
          onChange={handleChange}
          placeholder="Synthetic monitoring scenario note"
        />
      </label>
      <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.85rem" }}>
        <button type="submit" className="btn btn-primary" disabled={submitting}>
          {submitting ? "Saving..." : submitLabel}
        </button>
        {onCancel && (
          <button type="button" className="btn btn-secondary" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
    </form>
  );
}
