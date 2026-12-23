// Login gate (#23). Asks the API whether a password is set and whether this browser has a
// session; shows the login page until it does. Any 401 from the API (session expired, or
// logged out in another tab) brings the login page back. The live websocket sits inside the
// gate, so it only connects once logged in.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { UNAUTHORIZED_EVENT, api } from "../api/client";
import type { AuthStatus } from "../api/types";
import LoginPage from "../pages/LoginPage";
import "./auth.css";

interface AuthApi {
  /** null while unknown (API offline) */
  status: AuthStatus | null;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthApi>({ status: null, logout: async () => {} });

export function useAuth(): AuthApi {
  return useContext(AuthContext);
}

type Phase = { kind: "loading" } | { kind: "login" } | { kind: "ready"; status: AuthStatus | null };

export default function AuthGate({ children }: { children: ReactNode }) {
  const [phase, setPhase] = useState<Phase>({ kind: "loading" });

  const check = useCallback(async () => {
    try {
      const s = await api.authStatus();
      setPhase(s.auth_required && !s.authenticated ? { kind: "login" } : { kind: "ready", status: s });
    } catch {
      // API offline: show the dashboard, which explains that; a 401 later brings the login back
      setPhase({ kind: "ready", status: null });
    }
  }, []);

  useEffect(() => {
    void check();
    const onUnauthorized = () => setPhase({ kind: "login" });
    window.addEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
  }, [check]);

  const logout = useCallback(async () => {
    try {
      await api.logout();
    } finally {
      setPhase({ kind: "login" });
    }
  }, []);

  const value = useMemo<AuthApi>(() => ({ status: phase.kind === "ready" ? phase.status : null, logout }), [phase, logout]);

  if (phase.kind === "loading") return <p className="muted center-msg">Loading…</p>;
  if (phase.kind === "login") return <LoginPage onLoggedIn={check} />;
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
