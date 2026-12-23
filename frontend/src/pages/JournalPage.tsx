// Journal & stats (#34): how executed paper trades did, what proposals that never traded
// (shadow signals, rejected, expired) would have done, and a per-trade journal with notes,
// tags, wash-sale flags and CSV export.
import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { Link } from "react-router";
import { api, type JournalParams } from "../api/client";
import type { ActualStats, Grouped, HypotheticalStats, JournalList, JournalRow, StatsResponse } from "../api/types";
import { Notice, SideTag, StatusBadge } from "../components/bits";
import { dateTimeET, money, price } from "../lib/format";
import "./JournalPage.css";

type Scope = NonNullable<JournalParams["scope"]>;
const SCOPES: [Scope, string][] = [
  ["shown", "Shown to me"],
  ["trades", "Executed trades"],
  ["shadow", "Shadow signals"],
  ["all", "Everything"],
];
const PRESETS: [string, number | null][] = [
  ["7 days", 7],
  ["30 days", 30],
  ["90 days", 90],
  ["All", null],
];
export const POLL_MS = 3000;
const MAX_POLLS = 40;

/** YYYY-MM-DD in New York, `daysAgo` days before today. */
export function etDate(daysAgo = 0, now: Date = new Date()): string {
  const d = new Date(now.getTime() - daysAgo * 86_400_000);
  return d.toLocaleDateString("en-CA", { timeZone: "America/New_York" });
}

export function pct(x: number | null | undefined): string {
  return x == null || !Number.isFinite(x) ? "–" : `${(x * 100).toFixed(1)}%`;
}

export function rMult(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return "–";
  return `${x > 0 ? "+" : ""}${x.toFixed(2)}R`;
}

function mins(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return "–";
  return x >= 90 ? `${(x / 60).toFixed(1)} h` : `${Math.round(x)} min`;
}

function Pnl({ v }: { v: number | null | undefined }) {
  if (v == null || !Number.isFinite(v)) return <span className="muted">–</span>;
  return <span className={v > 0 ? "pl-pos" : v < 0 ? "pl-neg" : ""}>{(v > 0 ? "+" : "") + money(v)}</span>;
}

function R({ v }: { v: number | null | undefined }) {
  if (v == null || !Number.isFinite(v)) return <span className="muted">–</span>;
  return <span className={v > 0 ? "pl-pos" : v < 0 ? "pl-neg" : ""}>{rMult(v)}</span>;
}

function Tile({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

// ---------------------------------------------------------------- stats

function ActualTiles({ s }: { s: ActualStats }) {
  return (
    <dl className="kv kv-row tiles">
      <Tile label="Trades">{s.count}</Tile>
      <Tile label="Win rate">{pct(s.win_rate)}</Tile>
      <Tile label="Avg R">
        <R v={s.avg_r} />
      </Tile>
      <Tile label="Avg P&L">
        <Pnl v={s.avg_pnl} />
      </Tile>
      <Tile label="Total P&L">
        <Pnl v={s.total_pnl} />
      </Tile>
      <Tile label="Max drawdown">{s.max_drawdown ? money(-s.max_drawdown) : money(0)}</Tile>
      <Tile label="Avg hold">{mins(s.avg_hold_min)}</Tile>
      <Tile label="Approval rate">{pct(s.approval_rate)}</Tile>
      <Tile label="Approved">{s.approved}</Tile>
      <Tile label="Rejected">{s.rejected}</Tile>
      <Tile label="Expired">{s.expired}</Tile>
      <Tile label="Open">{s.open}</Tile>
    </dl>
  );
}

function ActualTable({ title, rows }: { title: string; rows: Grouped<ActualStats>[] }) {
  if (!rows.length) return null;
  return (
    <div className="table-scroll">
      <table aria-label={title}>
        <caption>{title}</caption>
        <thead>
          <tr>
            {["", "Proposed", "Approval", "Rejected", "Expired", "Trades", "Win rate", "Avg R", "Total R", "Avg $", "Total $", "Max DD", "Avg hold"].map((h) => (
              <th key={h} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((g) => (
            <tr key={g.key}>
              <th scope="row">{g.key}</th>
              <td className="num">{g.proposed}</td>
              <td className="num">{pct(g.approval_rate)}</td>
              <td className="num">{g.rejected}</td>
              <td className="num">{g.expired}</td>
              <td className="num">{g.count}</td>
              <td className="num">{pct(g.win_rate)}</td>
              <td className="num">
                <R v={g.avg_r} />
              </td>
              <td className="num">
                <R v={g.count ? g.total_r : null} />
              </td>
              <td className="num">
                <Pnl v={g.avg_pnl} />
              </td>
              <td className="num">
                <Pnl v={g.count ? g.total_pnl : null} />
              </td>
              <td className="num">{g.count ? money(-g.max_drawdown) : "–"}</td>
              <td className="num">{mins(g.avg_hold_min)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function skippedText(s: Record<string, number>): string {
  const parts = Object.entries(s).map(([k, n]) => `${n} ${k.replace(/_/g, " ")}`);
  return parts.length ? parts.join(", ") : "–";
}

function HypoTable({ title, rows }: { title: string; rows: Grouped<HypotheticalStats>[] }) {
  if (!rows.length) return null;
  return (
    <div className="table-scroll">
      <table aria-label={title}>
        <caption>{title}</caption>
        <thead>
          <tr>
            {["", "Signals", "Labeled", "Win rate", "Avg R", "Total R", "Total $", "Max DD (R)", "Avg hold", "Not yet labeled", "Skipped"].map((h) => (
              <th key={h} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((g) => (
            <tr key={g.key}>
              <th scope="row">{g.key}</th>
              <td className="num">{g.signals}</td>
              <td className="num">{g.count}</td>
              <td className="num">{pct(g.win_rate)}</td>
              <td className="num">
                <R v={g.avg_r} />
              </td>
              <td className="num">
                <R v={g.count ? g.total_r : null} />
              </td>
              <td className="num">
                <Pnl v={g.count ? g.total_pnl : null} />
              </td>
              <td className="num">{g.count ? `-${g.max_drawdown_r.toFixed(2)}R` : "–"}</td>
              <td className="num">{mins(g.avg_hold_min)}</td>
              <td className="num">{g.unlabeled}</td>
              <td className="small">{skippedText(g.skipped)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ---------------------------------------------------------------- journal rows

function parseTags(text: string): string[] {
  return text
    .split(",")
    .map((t) => t.trim())
    .filter(Boolean);
}

function EditRow({ row, onSaved, onCancel }: { row: JournalRow; onSaved: (r: Pick<JournalRow, "notes" | "tags">) => void; onCancel: () => void }) {
  const [notes, setNotes] = useState(row.notes ?? "");
  const [tags, setTags] = useState(row.tags.join(", "));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => ref.current?.focus(), []);

  const save = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await api.saveJournal(row.proposal_id, { notes, tags: parseTags(tags) });
      onSaved({ notes: res.notes, tags: res.tags });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  return (
    <form className="journal-edit" onSubmit={save} aria-label={`Journal for #${row.proposal_id}`}>
      <label htmlFor={`notes-${row.proposal_id}`}>Notes</label>
      <textarea id={`notes-${row.proposal_id}`} ref={ref} rows={3} maxLength={10000} value={notes} onChange={(e) => setNotes(e.target.value)} />
      <label htmlFor={`tags-${row.proposal_id}`}>Tags (comma-separated)</label>
      <input id={`tags-${row.proposal_id}`} value={tags} onChange={(e) => setTags(e.target.value)} placeholder="e.g. fomo, followed plan" />
      {error && (
        <p className="fail small" role="alert">
          {error}
        </p>
      )}
      <div className="btn-row">
        <button type="submit" className="btn btn-primary" disabled={busy}>
          {busy ? "Saving…" : "Save"}
        </button>
        <button type="button" className="btn" onClick={onCancel} disabled={busy}>
          Cancel
        </button>
      </div>
    </form>
  );
}

function Outcome({ r }: { r: JournalRow }) {
  if (r.source === "actual") return <span title="Paper fill and exit">{r.outcome ?? "closed"}</span>;
  if (r.source === "hypothetical")
    return (
      <span title="Simulated: never traded">
        {r.outcome} <span className="tag">hypothetical</span>
      </span>
    );
  if (r.outcome_status === "skipped") return <span className="muted">not simulated ({(r.skip_reason ?? "").replace(/_/g, " ")})</span>;
  if (r.outcome_status === "pending") return <span className="muted">not labeled yet</span>;
  if (r.kind === "open") return <span>open</span>;
  return <span className="muted">–</span>;
}

function WashFlag({ w }: { w: JournalRow["wash_sale"] }) {
  if (!w) return null;
  const ids = w.matches.map((m) => `#${m.proposal_id} (${m.days > 0 ? "+" : ""}${m.days} d)`).join(", ");
  return (
    <span className="wash" title={`${w.note} Same-symbol entries: ${ids}`}>
      wash sale?
    </span>
  );
}

function JournalTable({ rows, onUpdate }: { rows: JournalRow[]; onUpdate: (id: number, r: Pick<JournalRow, "notes" | "tags">) => void }) {
  const [editing, setEditing] = useState<number | null>(null);
  if (!rows.length) return <p className="muted">Nothing in this range.</p>;
  return (
    <div className="table-scroll">
      <table aria-label="Journal entries">
        <thead>
          <tr>
            {["Time", "#", "Symbol", "Side", "Strategy", "Status", "Outcome", "Entry → exit", "P&L", "R", "Hold", "Tags", "Notes", ""].map((h, i) => (
              <th key={i} scope="col">
                {h || <span className="sr-only">Actions</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.proposal_id} className={r.source === "hypothetical" ? "row-hypo" : undefined}>
              <td className="small">{dateTimeET(r.created_at)}</td>
              <td>
                <Link to={r.link} aria-label={`Decision trail for #${r.proposal_id}`}>
                  #{r.proposal_id}
                </Link>
              </td>
              <td className="sym">{r.symbol}</td>
              <td>
                <SideTag side={r.side} />
              </td>
              <td>{r.strategy}</td>
              <td>
                <StatusBadge status={r.status} />
                {r.reject_reason && <div className="small muted">{r.reject_reason}</div>}
              </td>
              <td>
                <Outcome r={r} /> <WashFlag w={r.wash_sale} />
              </td>
              <td className="num small">{r.entry_price != null ? `${price(r.entry_price)} → ${price(r.exit_price)}` : "–"}</td>
              <td className="num">
                <Pnl v={r.pnl} />
              </td>
              <td className="num">
                <R v={r.r} />
              </td>
              <td className="num">{mins(r.hold_min)}</td>
              <td>
                {r.tags.map((t) => (
                  <span key={t} className="tag">
                    {t}
                  </span>
                ))}
              </td>
              <td className="notes-cell">
                {editing === r.proposal_id ? (
                  <EditRow
                    row={r}
                    onCancel={() => setEditing(null)}
                    onSaved={(u) => {
                      onUpdate(r.proposal_id, u);
                      setEditing(null);
                    }}
                  />
                ) : (
                  <span className="notes">{r.notes ?? ""}</span>
                )}
              </td>
              <td>
                {editing !== r.proposal_id && (
                  <button type="button" className="btn btn-small" onClick={() => setEditing(r.proposal_id)} aria-label={`Edit notes for #${r.proposal_id}`}>
                    {r.notes || r.tags.length ? "Edit" : "Add note"}
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ---------------------------------------------------------------- page

export default function JournalPage({ pollMs = POLL_MS }: { pollMs?: number }) {
  const [start, setStart] = useState(() => etDate(29));
  const [end, setEnd] = useState(() => etDate(0));
  const [scope, setScope] = useState<Scope>("shown");
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [journal, setJournal] = useState<JournalList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const polls = useRef(0);

  const range = { start: start || undefined, end: end || undefined };
  const load = useCallback(async () => {
    try {
      const r = { start: start || undefined, end: end || undefined };
      const [s, j] = await Promise.all([api.journalStats(r), api.journal({ ...r, scope })]);
      setStats(s);
      setJournal(j);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [start, end, scope]);

  useEffect(() => {
    polls.current = 0;
    void load();
  }, [load]);

  // hypothetical outcomes are computed in the background: refresh until they are in
  const labeling = stats?.labeling;
  useEffect(() => {
    if (!pollMs || !labeling || !labeling.pending || !labeling.running || labeling.last_error) return;
    if (polls.current >= MAX_POLLS) return;
    const t = setTimeout(() => {
      polls.current += 1;
      void load();
    }, pollMs);
    return () => clearTimeout(t);
  }, [labeling, load, pollMs]);

  const preset = (days: number | null) => {
    if (days == null) {
      setStart("");
      setEnd("");
    } else {
      setStart(etDate(days - 1));
      setEnd(etDate(0));
    }
  };

  const onUpdate = (id: number, u: Pick<JournalRow, "notes" | "tags">) =>
    setJournal((j) => (j ? { ...j, items: j.items.map((r) => (r.proposal_id === id ? { ...r, ...u } : r)) } : j));

  const a = stats?.actual;
  const h = stats?.hypothetical;
  return (
    <section aria-labelledby="journal-h" className="journal-page">
      <div className="page-head">
        <h1 id="journal-h">Journal &amp; stats</h1>
        <div className="controls">
          <label>
            From <input type="date" value={start} onChange={(e) => setStart(e.target.value)} aria-label="From date" />
          </label>
          <label>
            To <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} aria-label="To date" />
          </label>
          {PRESETS.map(([label, days]) => (
            <button key={label} type="button" className="btn btn-small" onClick={() => preset(days)}>
              {label}
            </button>
          ))}
          <a className="btn btn-small" href={api.journalCsvUrl({ ...range, scope })} download>
            Export CSV
          </a>
        </div>
      </div>

      {error && (
        <Notice kind="error" title="Could not load the journal">
          {error}
        </Notice>
      )}
      {labeling && labeling.pending > 0 && (
        <Notice kind={labeling.last_error ? "warn" : "info"} title={labeling.last_error ? "Some outcomes could not be simulated yet" : "Simulating outcomes…"}>
          {labeling.last_error
            ? `${labeling.pending} proposals are waiting for bar data: ${labeling.last_error}. Retried every few minutes.`
            : `${labeling.pending} never-traded proposals are being labeled against stored bars; this page refreshes when they are done.`}
        </Notice>
      )}

      {a && (
        <section className="card" aria-labelledby="actual-h">
          <h2 id="actual-h">Executed paper trades</h2>
          <ActualTiles s={a.overall} />
          <ActualTable title="By strategy" rows={a.by_strategy} />
          <ActualTable title="By side" rows={a.by_side} />
          <details>
            <summary>By day ({a.by_day.length})</summary>
            <ActualTable title="By day" rows={a.by_day} />
          </details>
        </section>
      )}

      {h && (
        <section className="card" aria-labelledby="hypo-h">
          <h2 id="hypo-h">What would have happened</h2>
          <p className="muted small">
            Proposals that never traded (shadow signals, rejected, expired, cancelled), simulated net of costs on stored bars once each
            session is over. Shadow mode is a forward test: compare these with the research results before enabling a strategy.
          </p>
          <HypoTable title="By kind" rows={h.by_kind} />
          <HypoTable title="By strategy (never traded)" rows={h.by_strategy} />
          <HypoTable title="By side (never traded)" rows={h.by_side} />
          <details>
            <summary>By day ({h.by_day.length})</summary>
            <HypoTable title="By day (never traded)" rows={h.by_day} />
          </details>
          {!h.by_kind.length && <p className="muted">No never-traded proposals in this range.</p>}
        </section>
      )}

      <section className="card" aria-labelledby="entries-h">
        <div className="page-head">
          <h2 id="entries-h">Journal</h2>
          <label>
            Show{" "}
            <select value={scope} onChange={(e) => setScope(e.target.value as Scope)} aria-label="Journal rows">
              {SCOPES.map(([v, label]) => (
                <option key={v} value={v}>
                  {label}
                </option>
              ))}
            </select>
          </label>
        </div>
        {journal ? (
          <>
            {journal.total > journal.count && (
              <p className="muted small">
                Showing the newest {journal.count} of {journal.total}. Export CSV for all.
              </p>
            )}
            <JournalTable rows={journal.items} onUpdate={onUpdate} />
          </>
        ) : (
          !error && <p className="muted">Loading…</p>
        )}
      </section>

      {stats && (
        <footer className="muted small journal-notes">
          <p>{stats.method}</p>
          <p>
            <span className="wash">wash sale?</span> {stats.wash_sale_note}
          </p>
        </footer>
      )}
    </section>
  );
}
