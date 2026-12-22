export function price(n: number | null | undefined, digits = 2): string {
  if (n == null || !Number.isFinite(n)) return "–";
  return n.toFixed(digits);
}

export function money(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return "–";
  return n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 2 });
}

export function num(v: unknown, digits = 4): string {
  if (v == null) return "–";
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return "–";
    return Number.isInteger(v) ? String(v) : String(Number(v.toFixed(digits)));
  }
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

/** Max loss if the stop fills exactly: shares × |entry − stop|. */
export function maxLoss(p: { shares: number; entry: number; stop: number; risk_per_share?: number | null }): number {
  const rps = p.risk_per_share ?? Math.abs(p.entry - p.stop);
  return Math.round(p.shares * rps * 100) / 100;
}

export function timeET(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "–";
  return d.toLocaleTimeString("en-US", {
    timeZone: "America/New_York",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }) + " ET";
}

export function dateTimeET(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "–";
  return (
    d.toLocaleString("en-US", {
      timeZone: "America/New_York",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }) + " ET"
  );
}

/** "4:05" / "1:02:03"; negative input clamps to 0:00. */
export function duration(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

export function humanize(key: string): string {
  return key.replace(/_/g, " ");
}
