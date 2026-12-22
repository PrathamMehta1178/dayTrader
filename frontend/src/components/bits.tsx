// Small shared pieces: status badge, side tag, countdown, notices.
import { useEffect, useState, type ReactNode } from "react";
import { duration } from "../lib/format";

export function StatusBadge({ status }: { status: string }) {
  const s = String(status).toUpperCase();
  const label = s === "SHADOW" ? "shadow" : s.toLowerCase();
  return (
    <span className={`badge badge-${s.toLowerCase()}`} title={s === "SHADOW" ? "Shadow signal: logged for research, not tradable" : s}>
      {label}
    </span>
  );
}

export function SideTag({ side }: { side: string }) {
  const long = side.toLowerCase() === "long";
  return <span className={`side ${long ? "side-long" : "side-short"}`}>{long ? "▲ long" : "▼ short"}</span>;
}

/** Re-renders every `ms` and returns Date.now(). */
export function useNow(ms = 1000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(t);
  }, [ms]);
  return now;
}

/** Time left until `expiresAt`; only meaningful while the proposal is pending. */
export function Countdown({ expiresAt, active }: { expiresAt: string | null | undefined; active: boolean }) {
  const now = useNow();
  if (!active || !expiresAt) return <span className="muted">–</span>;
  const left = Date.parse(expiresAt) - now;
  if (left <= 0) return <span className="countdown expired">expired</span>;
  return (
    <span className={`countdown ${left < 60_000 ? "urgent" : ""}`} aria-label={`expires in ${duration(left)}`}>
      {duration(left)}
    </span>
  );
}

export function Notice({ kind = "info", title, children }: { kind?: "info" | "warn" | "error"; title?: string; children?: ReactNode }) {
  return (
    <div className={`notice notice-${kind}`} role={kind === "error" ? "alert" : "status"}>
      {title && <strong>{title}</strong>}
      {children && <div>{children}</div>}
    </div>
  );
}

export function PassFail({ passed }: { passed: boolean }) {
  return (
    <span className={passed ? "pass" : "fail"} aria-label={passed ? "pass" : "fail"}>
      {passed ? "✓" : "✗"}
    </span>
  );
}
