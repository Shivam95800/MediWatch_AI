import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "../api/client.js";
import { useAlertsSocket } from "../hooks/useAlertsSocket.js";

const AppContext = createContext(null);

export function AppProvider({ children }) {
  const [health, setHealth] = useState(null);
  const [models, setModels] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [loadingSystem, setLoadingSystem] = useState(true);

  const refreshSystem = useCallback(async () => {
    setLoadingSystem(true);
    try {
      const [h, m, a] = await Promise.all([
        api.getHealth().catch(() => null),
        api.getModels().catch(() => []),
        api.listAlerts({ limit: 50 }).catch(() => []),
      ]);
      setHealth(h);
      setModels(Array.isArray(m) ? m : []);
      setAlerts(Array.isArray(a) ? a : []);
    } finally {
      setLoadingSystem(false);
    }
  }, []);

  useEffect(() => {
    refreshSystem();
  }, [refreshSystem]);

  const upsertAlert = useCallback((incoming) => {
    setAlerts((prev) => {
      const idx = prev.findIndex((a) => a.id === incoming.id);
      if (idx === -1) return [incoming, ...prev].slice(0, 100);
      const next = [...prev];
      next[idx] = incoming;
      return next;
    });
  }, []);

  const alertsWsStatus = useAlertsSocket(upsertAlert);
  const openAlertCount = alerts.filter((a) => a.status === "open").length;

  return (
    <AppContext.Provider
      value={{
        health,
        models,
        alerts,
        setAlerts,
        upsertAlert,
        openAlertCount,
        alertsWsStatus,
        loadingSystem,
        refreshSystem,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useAppContext() {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useAppContext must be used inside AppProvider");
  return ctx;
}
