// One websocket per tab, shared through context. Reconnects with capped exponential
// backoff. Every (re)connect yields a {type:"hello"} message, which pages use as the
// signal to refetch anything they may have missed while disconnected.
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import type { ServerMessage } from "./types";

export type LiveStatus = "connecting" | "open" | "closed";
type Listener = (msg: ServerMessage) => void;

interface LiveApi {
  status: LiveStatus;
  subscribe: (fn: Listener) => () => void;
}

const LiveContext = createContext<LiveApi>({ status: "closed", subscribe: () => () => {} });

export function backoffDelay(attempt: number, base = 1000, max = 30000): number {
  const d = Math.min(max, base * 2 ** attempt);
  return Math.round(d * (0.8 + Math.random() * 0.4));
}

export function wsUrl(loc: Location = window.location): string {
  return `${loc.protocol === "https:" ? "wss" : "ws"}://${loc.host}/ws`;
}

export function LiveProvider({ children, url }: { children: ReactNode; url?: string }) {
  const [status, setStatus] = useState<LiveStatus>("connecting");
  const listeners = useRef(new Set<Listener>());
  const subscribe = useCallback((fn: Listener) => {
    listeners.current.add(fn);
    return () => {
      listeners.current.delete(fn);
    };
  }, []);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let attempt = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let ping: ReturnType<typeof setInterval> | undefined;
    let stopped = false;

    const connect = () => {
      if (stopped) return;
      setStatus("connecting");
      try {
        ws = new WebSocket(url ?? wsUrl());
      } catch {
        schedule();
        return;
      }
      ws.onopen = () => {
        attempt = 0;
        setStatus("open");
        ping = setInterval(() => ws?.readyState === WebSocket.OPEN && ws.send("ping"), 25000);
      };
      ws.onmessage = (ev) => {
        let msg: ServerMessage;
        try {
          msg = JSON.parse(String(ev.data));
        } catch {
          return;
        }
        for (const fn of listeners.current) fn(msg);
      };
      ws.onclose = () => {
        clearInterval(ping);
        setStatus("closed");
        schedule();
      };
      ws.onerror = () => ws?.close();
    };
    const schedule = () => {
      if (stopped) return;
      timer = setTimeout(connect, backoffDelay(attempt++));
    };

    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
      clearInterval(ping);
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    };
  }, [url]);

  const value = useMemo<LiveApi>(() => ({ status, subscribe }), [status, subscribe]);
  return <LiveContext.Provider value={value}>{children}</LiveContext.Provider>;
}

/** Live connection status ("connecting" | "open" | "closed"). */
export function useLiveStatus(): LiveStatus {
  return useContext(LiveContext).status;
}

/** Call `fn` for every server message. `fn` may change between renders. */
export function useLiveMessages(fn: Listener): void {
  const { subscribe } = useContext(LiveContext);
  const ref = useRef(fn);
  useEffect(() => {
    ref.current = fn;
  });
  useEffect(() => subscribe((m) => ref.current(m)), [subscribe]);
}

/** Test helper: a provider whose messages are pushed by hand. */
export function TestLiveProvider({
  children,
  status = "open",
  register,
}: {
  children: ReactNode;
  status?: LiveStatus;
  register?: (emit: (m: ServerMessage) => void) => void;
}) {
  const listeners = useRef(new Set<Listener>());
  const subscribe = useCallback((fn: Listener) => {
    listeners.current.add(fn);
    return () => {
      listeners.current.delete(fn);
    };
  }, []);
  useEffect(() => {
    register?.((m) => listeners.current.forEach((fn) => fn(m)));
  }, [register]);
  return <LiveContext.Provider value={{ status, subscribe }}>{children}</LiveContext.Provider>;
}
