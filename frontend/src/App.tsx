import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router";
import { api } from "./api/client";
import { useLiveStatus } from "./api/live";
import type { Health } from "./api/types";
import BrokerPage from "./pages/BrokerPage";
import FeedPage from "./pages/FeedPage";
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
        </nav>
        <ConnectionStatus />
      </header>
      <main id="main" tabIndex={-1}>
        <Routes>
          <Route path="/" element={<FeedPage />} />
          <Route path="/proposals/:id" element={<ProposalPage />} />
          <Route path="/broker" element={<BrokerPage />} />
          <Route path="*" element={<p>Page not found.</p>} />
        </Routes>
      </main>
    </>
  );
}
