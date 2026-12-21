import { useEffect, useState } from "react";
import { connectReconnectingSocket } from "../api/websocket.js";

export function useAlertsSocket(onAlertEvent) {
  const [wsStatus, setWsStatus] = useState("disconnected");

  useEffect(() => {
    return connectReconnectingSocket("/ws/alerts", {
      onStatus: setWsStatus,
      onMessage: (frame) => {
        if ((frame.event === "alert_created" || frame.event === "alert_updated") && frame.payload) {
          onAlertEvent?.(frame.payload);
        }
      },
    });
  }, [onAlertEvent]);

  return wsStatus;
}
