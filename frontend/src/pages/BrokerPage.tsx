// Positions & orders (#29): the Alpaca *paper* account via the backend, P&L, and a
// close-position action with a confirm step. Refreshes itself every REFRESH_MS.
// Also: broker reconciliation warnings (#32) and the end-of-day flatten schedule (#33).
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router";
import { ApiError, api } from "../api/client";
import type { BrokerHealth, FlattenStatus, JournalTrade, PnlResponse } from "../api/types";
import { Notice, SideTag } from "../components/bits";
import { dateTimeET, humanize, money, num, price, timeET } from "../lib/format";

export const REFRESH_MS = 15_000;

type Load<T> = { kind: "loading" } | { kind: "ok"; data: T } | { kind: "error"; status?: number; message: string };

function useLoad<T>(fn: () => Promise<T>, deps: unknown[]): [Load<T>, () => void] {
  const [state, setState] = useState<Load<T>>({ kind: "loading" });
  const run = useCallback(() => {
    fn()
      .then((data) => setState({ kind: "ok", data }))
      .catch((e) => setState({ kind: "error", status: e instanceof ApiError ? e.status : undefined, message: e instanceof Error ? e.message : String(e) }));
  }, deps);
  useEffect(run, [run]);
  return [state, run];
}

const ACCOUNT_SHOW: [string, "money" | "num"][] = [
  ["equity", "money"],
  ["cash", "money"],
  ["buying_power", "money"],
  ["portfolio_value", "money"],
  ["long_market_value", "money"],
  ["short_market_value", "money"],
  ["daytrade_count", "num"],
  ["status", "num"],
];
const POS_COLS = ["symbol", "side", "qty", "avg_entry_price", "current_price", "market_value", "unrealized_pl", "unrealized_plpc", "unrealized_intraday_pl"];
const ORDER_COLS = ["symbol", "side", "type", "order_class", "status", "qty", "filled_qty", "filled_avg_price", "limit_price", "stop_price", "legs", "submitted_at"];

/** Green for a gain, red for a loss. */
export function Pl({ v }: { v: number | null | undefined }) {
  if (v == null || !Number.isFinite(v)) return <span className="muted">–</span>;
  const cls = v > 0 ? "pl-pos" : v < 0 ? "pl-neg" : "";
  return <span className={cls}>{(v > 0 ? "+" : "") + money(v)}</span>;
}

function legsSummary(legs: unknown): string {
  if (!Array.isArray(legs) || !legs.length) return "–";
  return legs
    .map((l: Record<string, unknown>) => {
      const px = (l.limit_price ?? l.stop_price) as number | null;
      return `${l.type ?? "?"} ${price(px)} (${l.status ?? "?"})`;
    })
    .join(", ");
}

function cell(k: string, v: unknown) {
  if (k.endsWith("_at")) return dateTimeET(v as string | null);
  if (k === "legs") return legsSummary(v);
  if (k === "unrealized_plpc" && typeof v === "number") return `${(v * 100).toFixed(2)}%`;
  if (/_pl$/.test(k) && typeof v === "number") return <Pl v={v} />;
  if (/price|value|cost/.test(k) && typeof v === "number") return money(v);
  return num(v);
}

function BrokerError({ status, message }: { status?: number; message: string }) {
  if (status === 503) {
    return (
      <Notice title="Paper broker not connected">
        The API has no Alpaca paper keys configured, so account data is not available. Add <code>ALPACA_API_KEY</code> and{" "}
        <code>ALPACA_SECRET_KEY</code> (paper keys) to <code>.env</code> and restart <code>daytrader serve</code>. Proposals still work without it.
      </Notice>
    );
  }
  return (
    <Notice kind="error" title="Could not reach the paper broker">
      {message}
    </Notice>
  );
}

function Table({
  rows,
  cols,
  empty,
  action,
}: {
  rows: Record<string, unknown>[];
  cols: string[];
  empty: string;
  action?: (row: Record<string, unknown>) => ReactNode;
}) {
  if (!rows.length) return <p className="muted">{empty}</p>;
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c} scope="col">
                {humanize(c)}
              </th>
            ))}
            {action && (
              <th scope="col">
                <span className="sr-only">Actions</span>
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={String(r.id ?? r.symbol ?? i)}>
              {cols.map((c) => (
                <td key={c}>{cell(c, r[c])}</td>
              ))}
              {action && <td>{action(r)}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PnlSummary({ pnl }: { pnl: PnlResponse }) {
  const b = pnl.broker;
  return (
    <>
      {pnl.broker_error && <p className="muted small">Broker figures unavailable: {pnl.broker_error}</p>}
      <dl className="kv kv-row">
      <div>
        <dt>Day P&amp;L</dt>
        <dd>{b ? <Pl v={b.day_pl} /> : "–"}</dd>
      </div>
      <div>
        <dt>Realized today</dt>
        <dd>{b ? <Pl v={b.realized_pl_today} /> : "–"}</dd>
      </div>
      <div>
        <dt>Unrealized</dt>
        <dd>{b ? <Pl v={b.unrealized_pl} /> : "–"}</dd>
      </div>
      <div>
        <dt>Unrealized today</dt>
        <dd>{b ? <Pl v={b.unrealized_intraday_pl} /> : "–"}</dd>
      </div>
      <div>
        <dt>dayTrader realized today</dt>
        <dd>
          <Pl v={pnl.journal.realized_pl_today} />
        </dd>
      </div>
      </dl>
    </>
  );
}

function TradesTable({ trades, empty, closed }: { trades: JournalTrade[]; empty: string; closed: boolean }) {
  if (!trades.length) return <p className="muted">{empty}</p>;
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th scope="col">proposal</th>
            <th scope="col">symbol</th>
            <th scope="col">side</th>
            <th scope="col">status</th>
            <th scope="col">qty</th>
            <th scope="col">fill</th>
            <th scope="col">stop / target</th>
            {closed && <th scope="col">exit</th>}
            {closed && <th scope="col">reason</th>}
            {closed && <th scope="col">realized P&amp;L</th>}
          </tr>
        </thead>
        <tbody>
          {trades.map((t) => (
            <tr key={t.proposal_id}>
              <td>
                <Link to={`/proposals/${t.proposal_id}`}>#{t.proposal_id}</Link>
              </td>
              <td>{t.symbol}</td>
              <td>
                <SideTag side={t.side} />
              </td>
              <td>{t.status.toLowerCase()}</td>
              <td>{t.filled_qty ?? t.shares}</td>
              <td>{price(t.filled_avg_price)}</td>
              <td>
                {price(t.stop)} / {price(t.target)}
              </td>
              {closed && <td>{price(t.exit_price)}</td>}
              {closed && <td>{t.exit_reason ?? "–"}</td>}
              {closed && (
                <td>
                  <Pl v={t.realized_pnl} />
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const FLATTEN_STATE: Record<string, string> = {
  waiting: "scheduled",
  flattening: "flattening now",
  flat: "done: dayTrader is flat",
  closed: "market closed",
  unknown: "market clock unavailable",
  starting: "starting",
  disabled: "DISABLED",
};

/** Reconciliation warnings as a banner; findings about things dayTrader does not own are info. */
export function BrokerHealthBanner({ health }: { health: BrokerHealth }) {
  if (!health.monitoring) return null;
  const problems = health.warnings.filter((w) => w.severity !== "info");
  const info = health.warnings.filter((w) => w.severity === "info");
  return (
    <>
      {problems.length > 0 && (
        <Notice kind={problems.some((w) => w.severity === "error") ? "error" : "warn"} title={`Broker check: ${problems.length} issue${problems.length > 1 ? "s" : ""}`}>
          <ul>
            {problems.map((w, i) => (
              <li key={i}>
                {w.proposal_id != null && <Link to={`/proposals/${w.proposal_id}`}>#{w.proposal_id}</Link>} {w.message}
              </li>
            ))}
          </ul>
        </Notice>
      )}
      {info.length > 0 && (
        <Notice title="Not opened by dayTrader (left alone)">
          <ul>
            {info.map((w, i) => (
              <li key={i}>{w.message}</li>
            ))}
          </ul>
        </Notice>
      )}
    </>
  );
}

export function FlattenInfo({ f }: { f: FlattenStatus }) {
  const when = f.market_open ? timeET : dateTimeET;
  return (
    <section className="card" aria-label="End-of-day flatten">
      <h2>End-of-day flatten</h2>
      {!f.enabled ? (
        <Notice kind="warn" title="End-of-day flatten is off">
          dayTrader positions are not closed before the close (EOD_FLATTEN_ENABLED=false). Bracket legs are day orders: anything open at the close is unprotected overnight.
        </Notice>
      ) : (
        <dl className="kv kv-row">
          <div>
            <dt>Next flatten</dt>
            <dd>{when(f.flatten_at)}</dd>
          </div>
          <div>
            <dt>Approvals stop</dt>
            <dd>{when(f.cutoff_at)}</dd>
          </div>
          <div>
            <dt>Close</dt>
            <dd>{when(f.close_at)}</dd>
          </div>
          <div>
            <dt>Status</dt>
            <dd>{FLATTEN_STATE[f.state] ?? f.state}</dd>
          </div>
        </dl>
      )}
      <p className="muted small">
        {f.minutes_before_close} min before the close (Alpaca market clock, so half days move with it), dayTrader cancels its open orders and closes its positions at
        market. Positions and orders it did not create are left alone.
      </p>
      {f.remaining.length > 0 && f.state === "flattening" && (
        <p className="small">Still open: {f.remaining.map((r) => `#${r.proposal_id} ${r.symbol} (${r.status.toLowerCase()})`).join(", ")}</p>
      )}
    </section>
  );
}

function CloseButton({ symbol, qty, onClosed }: { symbol: string; qty: unknown; onClosed: (msg: string) => void }) {
  const [mode, setMode] = useState<"idle" | "confirm" | "busy">("idle");
  const [error, setError] = useState<string | null>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (mode === "confirm") confirmRef.current?.focus();
  }, [mode]);

  const close = async () => {
    setMode("busy");
    setError(null);
    try {
      const r = await api.closePosition(symbol);
      setMode("idle");
      onClosed(`Close order sent for ${r.symbol}${r.cancelled_orders.length ? ` (cancelled ${r.cancelled_orders.length} open order(s) first)` : ""}.`);
    } catch (e) {
      setMode("idle");
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  if (mode === "confirm") {
    return (
      <div className="confirm" role="alertdialog" aria-labelledby={`close-${symbol}-h`}>
        <h3 id={`close-${symbol}-h`}>
          Close {num(qty)} {symbol} at market?
        </h3>
        <p className="muted small">Cancels its stop and target orders first. Paper account, fake money.</p>
        <div className="btn-row">
          <button ref={confirmRef} className="btn btn-reject" onClick={() => void close()}>
            Confirm close
          </button>
          <button className="btn" onClick={() => setMode("idle")}>
            Cancel
          </button>
        </div>
      </div>
    );
  }
  return (
    <>
      <button className="btn btn-reject" disabled={mode === "busy"} onClick={() => setMode("confirm")} aria-label={`Close ${symbol} position`}>
        {mode === "busy" ? "Closing…" : "Close…"}
      </button>
      {error && (
        <Notice kind="warn" title="Not closed">
          {error}
        </Notice>
      )}
    </>
  );
}

export default function BrokerPage({ refreshMs = REFRESH_MS }: { refreshMs?: number }) {
  const [orderStatus, setOrderStatus] = useState<"open" | "closed" | "all">("all");
  const [flash, setFlash] = useState<string | null>(null);
  const [account, reloadAccount] = useLoad(() => api.account(), []);
  const [positions, reloadPositions] = useLoad(() => api.positions(), []);
  const [orders, reloadOrders] = useLoad(() => api.orders(orderStatus), [orderStatus]);
  const [pnl, reloadPnl] = useLoad(() => api.pnl(), []);
  const [health, reloadHealth] = useLoad(() => api.brokerHealth(), []);
  const refresh = useCallback(() => {
    reloadAccount();
    reloadPositions();
    reloadOrders();
    reloadPnl();
    reloadHealth();
  }, [reloadAccount, reloadPositions, reloadOrders, reloadPnl, reloadHealth]);

  useEffect(() => {
    if (!refreshMs) return;
    const t = setInterval(refresh, refreshMs);
    return () => clearInterval(t);
  }, [refresh, refreshMs]);

  const onClosed = (msg: string) => {
    setFlash(msg);
    refresh();
  };

  return (
    <section aria-labelledby="broker-h">
      <div className="page-head">
        <h1 id="broker-h">Positions &amp; orders</h1>
        <div className="controls">
          <button className="btn" onClick={refresh}>
            Refresh
          </button>
        </div>
      </div>
      {flash && <Notice title={flash}>The order sync records the exit on the proposal once it fills.</Notice>}
      {health.kind === "ok" && <BrokerHealthBanner health={health.data} />}

      {account.kind === "error" ? (
        <BrokerError status={account.status} message={account.message} />
      ) : (
        <section className="card" aria-label="Account">
          <h2>Account {account.kind === "ok" && <span className="badge badge-shadow">paper</span>}</h2>
          {account.kind === "loading" ? (
            <p className="muted">Loading…</p>
          ) : (
            <dl className="kv kv-row">
              {ACCOUNT_SHOW.filter(([k]) => k in account.data).map(([k, kind]) => (
                <div key={k}>
                  <dt>{humanize(k)}</dt>
                  <dd>{kind === "money" ? money(account.data[k] as number) : num(account.data[k])}</dd>
                </div>
              ))}
            </dl>
          )}
        </section>
      )}

      <section className="card" aria-label="P&L">
        <h2>P&amp;L</h2>
        {pnl.kind === "loading" && <p className="muted">Loading…</p>}
        {pnl.kind === "error" && <BrokerError status={pnl.status} message={pnl.message} />}
        {pnl.kind === "ok" && <PnlSummary pnl={pnl.data} />}
      </section>

      {account.kind !== "error" || account.status !== 503 ? (
        <>
          <section className="card" aria-label="Positions">
            <h2>Positions</h2>
            {positions.kind === "loading" && <p className="muted">Loading…</p>}
            {positions.kind === "error" && <BrokerError status={positions.status} message={positions.message} />}
            {positions.kind === "ok" && (
              <Table
                rows={positions.data.items}
                cols={POS_COLS}
                empty="No open positions."
                action={(r) => <CloseButton symbol={String(r.symbol)} qty={r.qty} onClosed={onClosed} />}
              />
            )}
          </section>
          <section className="card" aria-label="Orders">
            <h2>
              Orders{" "}
              <select aria-label="Order status" value={orderStatus} onChange={(e) => setOrderStatus(e.target.value as typeof orderStatus)}>
                <option value="all">all</option>
                <option value="open">open</option>
                <option value="closed">closed</option>
              </select>
            </h2>
            {orders.kind === "loading" && <p className="muted">Loading…</p>}
            {orders.kind === "error" && <BrokerError status={orders.status} message={orders.message} />}
            {orders.kind === "ok" && <Table rows={orders.data.items} cols={ORDER_COLS} empty="No orders." />}
          </section>
        </>
      ) : null}

      {health.kind === "ok" && health.data.flatten && <FlattenInfo f={health.data.flatten} />}

      {pnl.kind === "ok" && (
        <section className="card" aria-label="dayTrader trades">
          <h2>dayTrader trades</h2>
          <h3>Open</h3>
          <TradesTable trades={pnl.data.journal.open} empty="No open dayTrader trades." closed={false} />
          <h3>Closed today</h3>
          <TradesTable trades={pnl.data.journal.closed_today} empty="No trades closed today." closed />
        </section>
      )}
    </section>
  );
}
