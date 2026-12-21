const WS_BASE = import.meta.env.VITE_WS_BASE_URL || "ws://localhost:8000";

export function connectReconnectingSocket(path, { onMessage, onStatus } = {}) {
  let socket = null;
  let closedByUser = false;
  let retryAttempt = 0;
  let reconnectTimer = null;
  let pingTimer = null;

  const stopPing = () => {
    if (pingTimer) {
      clearInterval(pingTimer);
      pingTimer = null;
    }
  };

  const open = () => {
    if (closedByUser) return;
    onStatus?.("connecting");
    socket = new WebSocket(`${WS_BASE}${path}`);

    socket.onopen = () => {
      retryAttempt = 0;
      onStatus?.("connected");
      stopPing();
      pingTimer = setInterval(() => {
        if (socket?.readyState === WebSocket.OPEN) {
          socket.send(JSON.stringify({ event: "ping" }));
        }
      }, 25000);
    };

    socket.onmessage = (event) => {
      try {
        const frame = JSON.parse(event.data);
        onMessage?.(frame);
      } catch {
        // Ignore malformed frames cleanly.
      }
    };

    socket.onclose = () => {
      stopPing();
      if (closedByUser) {
        onStatus?.("disconnected");
        return;
      }
      onStatus?.("reconnecting");
      const delay = Math.min(15000, 1000 * 2 ** retryAttempt);
      retryAttempt += 1;
      reconnectTimer = setTimeout(open, delay);
    };

    socket.onerror = () => {
      socket?.close();
    };
  };

  open();

  return () => {
    closedByUser = true;
    stopPing();
    if (reconnectTimer) clearTimeout(reconnectTimer);
    socket?.close();
  };
}
