// Decision-trail sections for the proposal detail page.
import type { AuditEvent, Check, MLTrail, RiskTrail } from "../api/types";
import { dateTimeET, humanize, money, num } from "../lib/format";
import { PassFail } from "./bits";

const capitalize = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

export function ChecksTable({ title, checks, caption }: { title: string; checks: Check[]; caption?: string }) {
  const failed = checks.filter((c) => !c.passed).length;
  return (
    <section className="card" aria-label={title}>
      <h2>
        {title}{" "}
        <span className={failed ? "fail small" : "pass small"}>
          {checks.length - failed}/{checks.length} passed
        </span>
      </h2>
      {caption && <p className="muted small">{caption}</p>}
      {checks.length === 0 ? (
        <p className="muted">No checks recorded.</p>
      ) : (
        <div className="table-scroll">
          <table className="checks">
            <thead>
              <tr>
                <th scope="col">
                  <span className="sr-only">result</span>
                </th>
                <th scope="col">check</th>
                <th scope="col">value</th>
                <th scope="col">threshold</th>
                <th scope="col">detail</th>
              </tr>
            </thead>
            <tbody>
              {checks.map((c, i) => (
                <tr key={`${c.name}-${i}`} className={c.passed ? "" : "row-fail"}>
                  <td>
                    <PassFail passed={!!c.passed} />
                  </td>
                  <th scope="row">{humanize(c.name)}</th>
                  <td className="num">{num(c.value)}</td>
                  <td className="mono">{c.threshold}</td>
                  <td className="muted">{c.detail || ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

const SIZING_KEYS: [string, string, "money" | "num" | "pct"][] = [
  ["equity", "Account equity", "money"],
  ["risk_pct", "Risk per trade", "pct"],
  ["risk_dollars", "Risk budget", "money"],
  ["risk_per_share", "Risk per share (|entry − stop|)", "money"],
  ["raw_shares", "Shares from risk", "num"],
  ["position_cap_shares", "Position-value cap", "num"],
  ["buying_power_cap_shares", "Buying-power cap", "num"],
  ["shares", "Final shares", "num"],
  ["binding_constraint", "Binding constraint", "num"],
  ["position_value", "Position value", "money"],
  ["dollars_at_risk", "Dollars at risk", "money"],
];

export function SizingPanel({ risk }: { risk?: RiskTrail }) {
  const sizing = risk?.sizing;
  if (!sizing) {
    return (
      <section className="card" aria-label="Risk sizing">
        <h2>Risk sizing</h2>
        <p className="muted">No sizing recorded.</p>
      </section>
    );
  }
  const steps = Array.isArray(sizing.steps) ? (sizing.steps as string[]) : [];
  const fmt = (v: unknown, kind: string) =>
    kind === "money" && typeof v === "number" ? money(v) : kind === "pct" && v != null ? `${v}%` : num(v);
  return (
    <section className="card" aria-label="Risk sizing">
      <h2>Risk sizing</h2>
      {steps.length > 0 && (
        <ol className="steps">
          {steps.map((s, i) => (
            <li key={i} className="mono">
              {s}
            </li>
          ))}
        </ol>
      )}
      <dl className="kv">
        {SIZING_KEYS.filter(([k]) => k in sizing).map(([k, label, kind]) => (
          <div key={k}>
            <dt>{label}</dt>
            <dd>{fmt(sizing[k], kind)}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

export function MLPanel({ ml, score, modelVersion }: { ml?: MLTrail | null; score?: number | null; modelVersion?: string | null }) {
  if (!ml && score == null) {
    return (
      <section className="card" aria-label="ML score">
        <h2>ML score</h2>
        <p className="muted">No ML score for this proposal (no model loaded when it was made).</p>
      </section>
    );
  }
  const contribs = [...(ml?.contributions ?? [])].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 10);
  const maxAbs = Math.max(1e-9, ...contribs.map((c) => Math.abs(c.contribution)));
  return (
    <section className="card" aria-label="ML score">
      <h2>ML score</h2>
      <dl className="kv">
        {ml?.probability != null && (
          <div>
            <dt>{capitalize(ml.probability_label ?? "probability target first")}</dt>
            <dd>{(ml.probability * 100).toFixed(1)}%</dd>
          </div>
        )}
        {ml?.expected_r != null && (
          <div>
            <dt>{capitalize(ml.score_label ?? "expected R")}</dt>
            <dd>{num(ml.expected_r, 3)}</dd>
          </div>
        )}
        <div>
          <dt>Score</dt>
          <dd>{num(score ?? ml?.score, 3)}</dd>
        </div>
        {ml?.threshold != null && (
          <div>
            <dt>Threshold</dt>
            <dd>
              {num(ml.threshold, 3)} {ml.passed != null && <span className={ml.passed ? "pass" : "fail"}>{ml.passed ? "passed" : "below"}</span>}
            </dd>
          </div>
        )}
        <div>
          <dt>Model</dt>
          <dd className="mono">{modelVersion ?? ml?.model_version ?? "–"}</dd>
        </div>
      </dl>
      {contribs.length > 0 && (
        <>
          <h3>Top feature contributions</h3>
          <p className="muted small">Positive pushes the score up, negative pushes it down.</p>
          <ul className="contribs">
            {contribs.map((c) => {
              const w = (Math.abs(c.contribution) / maxAbs) * 50;
              const pos = c.contribution >= 0;
              return (
                <li key={c.feature}>
                  <span className="c-label" title={c.feature}>
                    {c.label || humanize(c.feature)}
                    {c.value != null && <span className="muted"> = {num(c.value, 3)}</span>}
                  </span>
                  <span className="c-bar" aria-hidden>
                    <span className={pos ? "bar-pos" : "bar-neg"} style={pos ? { left: "50%", width: `${w}%` } : { right: "50%", width: `${w}%` }} />
                  </span>
                  <span className={`c-val num ${pos ? "pass" : "fail"}`}>
                    {pos ? "+" : ""}
                    {c.contribution.toFixed(3)}
                  </span>
                </li>
              );
            })}
          </ul>
        </>
      )}
    </section>
  );
}

export function FeaturesTable({ features }: { features?: Record<string, unknown> }) {
  const entries = Object.entries(features ?? {});
  if (!entries.length) return null;
  return (
    <section className="card" aria-label="Features">
      <details>
        <summary>
          <h2 className="inline">Features ({entries.length})</h2>
        </summary>
        <dl className="kv kv-dense">
          {entries.map(([k, v]) => (
            <div key={k}>
              <dt className="mono">{k}</dt>
              <dd>{num(v)}</dd>
            </div>
          ))}
        </dl>
      </details>
    </section>
  );
}

export function AuditTimeline({ audit }: { audit: AuditEvent[] }) {
  return (
    <section className="card" aria-label="Audit trail">
      <h2>Audit trail</h2>
      <ol className="timeline">
        {audit.map((e) => (
          <li key={e.id}>
            <time dateTime={e.at ?? undefined}>{dateTimeET(e.at)}</time>
            <span>
              {e.from_status ? `${e.from_status.toLowerCase()} → ` : "created → "}
              <strong>{e.to_status.toLowerCase()}</strong> by {e.actor}
            </span>
            {e.note && <span className="muted note">“{e.note}”</span>}
          </li>
        ))}
      </ol>
    </section>
  );
}

export function OrdersList({ orders }: { orders: Record<string, unknown>[] }) {
  if (!orders.length) return null;
  const cols = ["status", "broker_order_id", "submitted_at", "filled_qty", "filled_avg_price", "exit_price", "exit_reason", "realized_pnl"];
  return (
    <section className="card" aria-label="Orders">
      <h2>Orders</h2>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {cols.map((c) => (
                <th key={c} scope="col">
                  {humanize(c)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {orders.map((o, i) => (
              <tr key={String(o.id ?? i)}>
                {cols.map((c) => (
                  <td key={c}>{c.endsWith("_at") ? dateTimeET(o[c] as string) : num(o[c])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
