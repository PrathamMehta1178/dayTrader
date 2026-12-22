import { useCallback, useEffect, useMemo, useReducer, useState } from "react";
import { Link } from "react-router";
import { api } from "../api/client";
import { useLiveMessages } from "../api/live";
import type { ProposalEvent } from "../api/types";
import { Countdown, Notice, SideTag, StatusBadge } from "../components/bits";
import {
  countShadow,
  feedReducer,
  initialFeed,
  isPending,
  isShadow,
  selectFeed,
  type SortKey,
  type StatusFilter,
} from "../feed/feedReducer";
import { price, timeET } from "../lib/format";

const SHADOW_KEY = "daytrader.showShadow";
const FRESH_MS = 4000;

function readShadowPref(): boolean {
  try {
    return localStorage.getItem(SHADOW_KEY) === "1";
  } catch {
    return false;
  }
}

export default function FeedPage() {
  const [state, dispatch] = useReducer(feedReducer, initialFeed);
  const [error, setError] = useState<string | null>(null);
  const [showShadow, setShowShadow] = useState(readShadowPref);
  const [sort, setSort] = useState<SortKey>("time");
  const [filter, setFilter] = useState<StatusFilter>("all");

  const load = useCallback(async () => {
    try {
      const res = await api.listProposals({ limit: 200 });
      dispatch({ type: "loaded", items: res.items });
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  useLiveMessages((m) => {
    if (m.type === "hello") {
      void load(); // (re)connected: catch up on anything missed
    } else if (m.type === "proposal.created" || m.type === "proposal.updated") {
      const event = m as ProposalEvent;
      dispatch({ type: "event", event });
      const id = event.proposal?.id;
      if (typeof id === "number") setTimeout(() => dispatch({ type: "settle", id }), FRESH_MS);
    }
  });

  const toggleShadow = (v: boolean) => {
    setShowShadow(v);
    try {
      localStorage.setItem(SHADOW_KEY, v ? "1" : "0");
    } catch {
      /* private mode */
    }
  };

  const items = useMemo(() => selectFeed(state, { showShadow, sort, filter }), [state, showShadow, sort, filter]);
  const pending = useMemo(() => Object.values(state.byId).filter(isPending).length, [state]);
  const shadowCount = countShadow(state);

  return (
    <section aria-labelledby="feed-h">
      <div className="page-head">
        <h1 id="feed-h">
          Proposals <span className="muted small">{pending} pending</span>
        </h1>
        <div className="controls" role="group" aria-label="Feed options">
          <label>
            Show{" "}
            <select value={filter} onChange={(e) => setFilter(e.target.value as StatusFilter)}>
              <option value="all">all</option>
              <option value="pending">pending only</option>
              <option value="decided">decided</option>
            </select>
          </label>
          <label>
            Sort{" "}
            <select value={sort} onChange={(e) => setSort(e.target.value as SortKey)}>
              <option value="time">newest first</option>
              <option value="score">ML score</option>
            </select>
          </label>
          <label className="check">
            <input type="checkbox" checked={showShadow} onChange={(e) => toggleShadow(e.target.checked)} />
            Show shadow signals{shadowCount ? ` (${shadowCount})` : ""}
          </label>
        </div>
      </div>

      {error && (
        <Notice kind="error" title="Could not load proposals">
          {error}. Is the API running (<code>uv run daytrader serve</code>)?
        </Notice>
      )}

      {state.loaded && items.length === 0 && !error && (
        <Notice title="No proposals to show">
          New proposals appear here live while the engine runs. Outside market hours, try the demo seed:{" "}
          <code>uv run python scripts/seed_demo.py</code> in <code>backend/</code>.
        </Notice>
      )}

      <ul className="feed" aria-label="Proposals" aria-live="polite">
        {items.map((p) => {
          const shadow = isShadow(p);
          const cls = ["feed-row", state.fresh[p.id] ? "fresh" : "", shadow ? "shadow" : "", isPending(p) ? "pending" : ""]
            .filter(Boolean)
            .join(" ");
          return (
            <li key={p.id} className={cls} data-testid={`row-${p.id}`}>
              <Link to={`/proposals/${p.id}`} className="feed-link" aria-label={`${p.symbol} ${p.side} ${p.strategy}, ${p.status}`}>
                <div className="feed-main">
                  <span className="sym">{p.symbol}</span>
                  <SideTag side={p.side} />
                  <span className="strategy">{p.strategy}</span>
                  <StatusBadge status={p.status} />
                </div>
                <dl className="feed-nums">
                  <div>
                    <dt>entry</dt>
                    <dd>{price(p.entry)}</dd>
                  </div>
                  <div>
                    <dt>stop</dt>
                    <dd>{price(p.stop)}</dd>
                  </div>
                  <div>
                    <dt>target</dt>
                    <dd>{price(p.target)}</dd>
                  </div>
                  <div>
                    <dt>shares</dt>
                    <dd>{p.shares}</dd>
                  </div>
                  <div>
                    <dt>R:R</dt>
                    <dd>{p.reward_risk ?? "–"}</dd>
                  </div>
                  <div>
                    <dt>score</dt>
                    <dd>{p.ml_score == null ? "–" : p.ml_score.toFixed(3)}</dd>
                  </div>
                  <div>
                    <dt>{isPending(p) ? "expires in" : "at"}</dt>
                    <dd>{isPending(p) ? <Countdown expiresAt={p.expires_at} active /> : timeET(p.created_at)}</dd>
                  </div>
                </dl>
              </Link>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
