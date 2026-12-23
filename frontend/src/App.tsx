import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router";
import { api } from "./api/client";
import { useLiveStatus } from "./api/live";
import type { Health } from "./api/types";
import { useAuth } from "./auth/AuthGate";
import BrokerPage from "./pages/BrokerPage";
import FeedPage from "./pages/FeedPage";
import JournalPage from "./pages/JournalPage";
import ProposalPage from "./pages/ProposalPage";

export function PaperBanner() {
  return (
    <div className="paper-banner" role="note">
      Paper trading — fake money only
    </div>
  );
}

function ConnectionStatus() {
  const live = useLiveStatus();
  const [health, setHealth] = useState<Health | null>(null);
  const [down, setDown] = useState(false);

  useEffect(() => {
    let alive = true;
    const check = () =>
      api
        .health()
        .then((h) => alive && (setHealth(h), setDown(false)))
        .catch(() => alive && setDown(true));
    void check();
    const t = setInterval(check, 15000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  const apiLabel = down ? "API offline" : health ? (health.status === "ok" ? "API ok" : `API ${health.status}`) : "API …";
  const liveLabel = live === "open" ? "live" : live === "connecting" ? "connecting…" : "reconnecting…";
  return (
    <div className="conn" aria-live="polite">
      <span className={`dot ${down ? "bad" : health ? "ok" : ""}`} aria-hidden />
      <span>{apiLabel}</span>
      <span className={`dot ${live === "open" ? "ok" : "warn"}`} aria-hidden />
      <span>{liveLabel}</span>
    </div>
  );
}

/** "No auth" note (no DASHBOARD_PASSWORD: local access only) or a sign-out button. */
export function AuthControl() {
  const { status, logout } = useAuth();
  if (!status) return null;
  if (!status.auth_required) {
    return (
      <span className="auth-note" title="DASHBOARD_PASSWORD is not set: the API only answers this computer. Set it before exposing the dashboard on a network.">
        No auth (localhost only)
      </span>
    );
  }
  return (
    <button type="button" className="btn btn-small" onClick={() => void logout()}>
      Sign out
    </button>
  );
}

export default function App() {
  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <PaperBanner />
      <header className="topbar">
        <NavLink to="/" className="brand">
          dayTrader
        </NavLink>
        <nav aria-label="Main">
          <NavLink to="/" end>
            Feed
          </NavLink>
          <NavLink to="/broker">Positions &amp; orders</NavLink>
          <NavLink to="/journal">Journal &amp; stats</NavLink>
        </nav>
        <ConnectionStatus />
        <AuthControl />
      </header>
      <main id="main" tabIndex={-1}>
        <Routes>
          <Route path="/" element={<FeedPage />} />
          <Route path="/proposals/:id" element={<ProposalPage />} />
          <Route path="/broker" element={<BrokerPage />} />
          <Route path="/journal" element={<JournalPage />} />
          <Route path="*" element={<p>Page not found.</p>} />
        </Routes>
      </main>
    </>
  );
}
