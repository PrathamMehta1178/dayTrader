// Single-user login (#23): the password is DASHBOARD_PASSWORD in the backend's .env.
import { useState, type FormEvent } from "react";
import { ApiError, api } from "../api/client";

export default function LoginPage({ onLoggedIn }: { onLoggedIn: () => void | Promise<void> }) {
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!password || busy) return;
    setBusy(true);
    setError(null);
    try {
      await api.login(password);
      setPassword("");
      await onLoggedIn();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setError("Wrong password.");
      else if (err instanceof ApiError && err.status === 429) setError("Too many failed attempts. Wait a few minutes and try again.");
      else setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <div className="paper-banner" role="note">
        Paper trading — fake money only
      </div>
      <main id="main" className="login">
        <form className="card login-card" onSubmit={submit} aria-labelledby="login-h">
          <h1 id="login-h">dayTrader</h1>
          <p className="muted small">Sign in to review and approve proposals.</p>
          <label htmlFor="login-pw">Password</label>
          <input
            id="login-pw"
            type="password"
            autoComplete="current-password"
            autoFocus
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
          {error && (
            <p className="fail small" role="alert">
              {error}
            </p>
          )}
          <button type="submit" className="btn btn-primary" disabled={busy || !password}>
            {busy ? "Signing in…" : "Sign in"}
          </button>
          <p className="muted small">
            The password is <code>DASHBOARD_PASSWORD</code> in the backend's <code>.env</code>.
          </p>
        </form>
      </main>
    </>
  );
}
