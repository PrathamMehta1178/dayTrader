// Read-only view of the Alpaca *paper* account, via the backend.
import { useCallback, useEffect, useState } from "react";
import { ApiError, api } from "../api/client";
import { Notice } from "../components/bits";
import { dateTimeET, humanize, money, num } from "../lib/format";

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
  ["pattern_day_trader", "num"],
  ["status", "num"],
];
const POS_COLS = ["symbol", "side", "qty", "avg_entry_price", "current_price", "market_value", "unrealized_pl", "unrealized_plpc"];
const ORDER_COLS = ["symbol", "side", "type", "order_class", "status", "qty", "filled_qty", "filled_avg_price", "limit_price", "stop_price", "submitted_at"];

function cell(k: string, v: unknown) {
  if (k.endsWith("_at")) return dateTimeET(v as string | null);
  if (k === "unrealized_plpc" && typeof v === "number") return `${(v * 100).toFixed(2)}%`;
  if (/price|value|_pl$|cost/.test(k) && typeof v === "number") return money(v);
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

function Table({ rows, cols, empty }: { rows: Record<string, unknown>[]; cols: string[]; empty: string }) {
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
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={String(r.id ?? r.symbol ?? i)}>
              {cols.map((c) => (
                <td key={c}>{cell(c, r[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function BrokerPage() {
  const [orderStatus, setOrderStatus] = useState<"open" | "closed" | "all">("all");
  const [account, reloadAccount] = useLoad(() => api.account(), []);
  const [positions, reloadPositions] = useLoad(() => api.positions(), []);
  const [orders, reloadOrders] = useLoad(() => api.orders(orderStatus), [orderStatus]);
  const refresh = () => {
    reloadAccount();
    reloadPositions();
    reloadOrders();
  };

  return (
    <section aria-labelledby="broker-h">
      <div className="page-head">
        <h1 id="broker-h">Paper account</h1>
        <div className="controls">
          <button className="btn" onClick={refresh}>
            Refresh
          </button>
        </div>
      </div>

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

      {account.kind !== "error" || account.status !== 503 ? (
        <>
          <section className="card" aria-label="Positions">
            <h2>Positions</h2>
            {positions.kind === "loading" && <p className="muted">Loading…</p>}
            {positions.kind === "error" && <BrokerError status={positions.status} message={positions.message} />}
            {positions.kind === "ok" && <Table rows={positions.data.items} cols={POS_COLS} empty="No open positions." />}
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
    </section>
  );
}
