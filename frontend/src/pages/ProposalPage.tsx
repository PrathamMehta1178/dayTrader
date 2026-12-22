import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router";
import { ApiError, api } from "../api/client";
import { useLiveMessages } from "../api/live";
import type { BarsResponse, ProposalDetail, ProposalEvent } from "../api/types";
import { Notice, SideTag, StatusBadge } from "../components/bits";
import DecisionPanel from "../components/DecisionPanel";
import PriceChart from "../components/PriceChart";
import { AuditTimeline, ChecksTable, FeaturesTable, MLPanel, OrdersList, SizingPanel } from "../components/Trail";
import { dateTimeET, money, maxLoss, price } from "../lib/format";

type BarsState = { kind: "loading" } | { kind: "ok"; data: BarsResponse } | { kind: "error"; message: string; status?: number };

export default function ProposalPage() {
  const id = Number(useParams().id);
  const [p, setP] = useState<ProposalDetail | null>(null);
  const [error, setError] = useState<{ message: string; status?: number } | null>(null);
  const [bars, setBars] = useState<BarsState>({ kind: "loading" });

  const load = useCallback(async () => {
    try {
      setP(await api.getProposal(id));
      setError(null);
    } catch (e) {
      setError({ message: e instanceof Error ? e.message : String(e), status: e instanceof ApiError ? e.status : undefined });
    }
  }, [id]);

  useEffect(() => {
    setP(null);
    void load();
  }, [load]);

  useEffect(() => {
    let alive = true;
    setBars({ kind: "loading" });
    api
      .getBars(id)
      .then((data) => alive && setBars({ kind: "ok", data }))
      .catch((e) => alive && setBars({ kind: "error", message: e instanceof Error ? e.message : String(e), status: e instanceof ApiError ? e.status : undefined }));
    return () => {
      alive = false;
    };
  }, [id]);

  useLiveMessages((m) => {
    if (m.type === "hello") void load();
    else if ((m.type === "proposal.created" || m.type === "proposal.updated") && (m as ProposalEvent).proposal?.id === id) void load();
  });

  if (!Number.isFinite(id)) return <Notice kind="error" title="Bad proposal id" />;
  if (error && !p) {
    return (
      <>
        <Link to="/">← Feed</Link>
        <Notice kind="error" title={error.status === 404 ? `Proposal ${id} not found` : "Could not load proposal"}>
          {error.status === 404 ? null : error.message}
        </Notice>
      </>
    );
  }
  if (!p) return <p className="muted">Loading proposal {id}…</p>;

  const trail = p.trail ?? {};
  const rationale = p.rationale ?? trail.rationale;
  const setupChecks = trail.checks ?? [];
  const riskChecks = trail.risk?.checks ?? [];

  return (
    <article className="detail" aria-labelledby="detail-h">
      <Link to="/" className="back">
        ← Feed
      </Link>
      <header className="detail-head">
        <h1 id="detail-h">
          {p.symbol} <SideTag side={p.side} /> <span className="strategy">{p.strategy}</span> <StatusBadge status={p.status} />
        </h1>
        <dl className="kv kv-row">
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
            <dt>max loss</dt>
            <dd>{money(maxLoss(p))}</dd>
          </div>
          <div>
            <dt>proposed</dt>
            <dd>{dateTimeET(p.created_at)}</dd>
          </div>
        </dl>
        {p.model_version === "demo" && <Notice kind="warn" title="Demo data">Made by the demo seed script, not by the live engine.</Notice>}
        {p.reject_reason && <p>Reject reason: “{p.reject_reason}”</p>}
      </header>

      <div className="detail-grid">
        <div className="col-main">
          <section className="card" aria-label="Chart">
            <h2>Chart</h2>
            {bars.kind === "loading" && <p className="muted">Loading bars…</p>}
            {bars.kind === "error" && (
              <Notice kind="info" title="Chart unavailable">
                {bars.status === 503
                  ? "The API could not load bars for this session (no Alpaca keys and no cached data?). The trail below is still complete."
                  : bars.message}
              </Notice>
            )}
            {bars.kind === "ok" &&
              (bars.data.bars.length ? (
                <PriceChart data={bars.data} side={p.side} />
              ) : (
                <p className="muted">No bars yet for {bars.data.session_date}.</p>
              ))}
          </section>

          <section className="card" aria-label="Rationale">
            <h2>Rationale</h2>
            {rationale ? <p className="rationale">{rationale}</p> : <p className="muted">No rationale written yet (the local LLM adds it shortly after the proposal).</p>}
          </section>

          <ChecksTable title="Strategy checks" checks={setupChecks} caption="Every rule that had to pass for the setup to fire." />
          <ChecksTable title="Risk checks" checks={riskChecks} caption="Account-level limits checked before sizing." />
        </div>

        <div className="col-side">
          <DecisionPanel proposal={p} onDecided={setP} onRefresh={load} />
          <MLPanel ml={trail.ml} score={p.ml_score} modelVersion={p.model_version} />
          <SizingPanel risk={trail.risk} />
          <AuditTimeline audit={p.audit ?? []} />
          <OrdersList orders={p.orders ?? []} />
          <FeaturesTable features={trail.features as Record<string, unknown> | undefined} />
        </div>
      </div>
    </article>
  );
}
