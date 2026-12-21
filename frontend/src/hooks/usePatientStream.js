import { useEffect, useState } from "react";
import { connectReconnectingSocket } from "../api/websocket.js";

const MAX_POINTS = 120;

export function usePatientStream(patientId) {
  const [vitals, setVitals] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [status, setStatus] = useState("disconnected");
  const [dataSource, setDataSource] = useState("simulated");

  useEffect(() => {
    if (!patientId) return undefined;
    setVitals([]);
    setAlerts([]);

    return connectReconnectingSocket(`/ws/patients/${patientId}`, {
      onStatus: setStatus,
      onMessage: (frame) => {
        if (frame.data_source) setDataSource(frame.data_source);
        if (frame.event === "snapshot") {
          setVitals((frame.payload?.vitals || []).slice(-MAX_POINTS));
        } else if (frame.event === "vital_reading" && frame.payload) {
          setVitals((prev) => [...prev.slice(-(MAX_POINTS - 1)), frame.payload]);
        } else if (
          (frame.event === "alert_created" || frame.event === "alert_updated") &&
          frame.payload
        ) {
          setAlerts((prev) => {
            const idx = prev.findIndex((a) => a.id === frame.payload.id);
            if (idx === -1) return [frame.payload, ...prev].slice(0, 50);
            const next = [...prev];
            next[idx] = frame.payload;
            return next;
          });
        }
      },
    });
  }, [patientId]);

  return { vitals, alerts, setAlerts, status, dataSource };
}
