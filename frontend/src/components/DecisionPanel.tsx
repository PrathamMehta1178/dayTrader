// Approve / reject with a confirm step. The server is the authority: buttons follow
// `actions` from the API, and a 409 (expired, or decided elsewhere) triggers a refresh
// plus a plain explanation.
import { useEffect, useId, useRef, useState } from "react";
import { api, conflictOf } from "../api/client";
import type { ProposalDetail } from "../api/types";
import { isShadow } from "../feed/feedReducer";
import { dateTimeET, maxLoss, money, price } from "../lib/format";
import { Countdown, Notice } from "./bits";

type Mode = "idle" | "confirm-approve" | "confirm-reject" | "busy";

interface Props {
  proposal: ProposalDetail;
  /** called with the server's new detail after a successful decision */
  onDecided: (p: ProposalDetail) => void;
  /** refetch after a conflict so the page shows the real state */
  onRefresh: () => Promise<unknown> | void;
}

export function explainConflict(error: string, status: string, message: string, p: ProposalDetail): string {
  if (error === "expired") {
    return `Too late: this proposal expired at ${dateTimeET(p.expires_at)} before the approval reached the server. It is now ${status || "EXPIRED"}; nothing was sent to the broker.`;
  }
  if (error === "illegal_transition") {
    return `This proposal can no longer be decided: it is already ${status || "decided"} (maybe from another tab or by the engine). ${message}`.trim();
  }
  return message || "The server refused the change.";
}

export default function DecisionPanel({ proposal: p, onDecided, onRefresh }: Props) {
  const [mode, setMode] = useState<Mode>("idle");
  const [note, setNote] = useState("");
  // share-size override (#27): 1..proposed; the server re-checks risk and caps it again
  const [sharesText, setSharesText] = useState(String(p.shares));
  const sharesId = useId();
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const noteId = useId();

  const shadow = isShadow(p);
  const canApprove = !shadow && p.actions.includes("approve");
  const canReject = !shadow && p.actions.includes("reject");
  const rps = p.risk_per_share ?? Math.abs(p.entry - p.stop);
  const parsed = Number(sharesText);
  const sharesValid = Number.isInteger(parsed) && parsed >= 1 && parsed <= p.shares;
  const shares = sharesValid ? parsed : p.shares;
  const loss = maxLoss({ ...p, shares });

  useEffect(() => {
    if (mode === "confirm-approve" || mode === "confirm-reject") confirmRef.current?.focus();
  }, [mode]);

  // a live update can remove the actions while the confirm box is open
  useEffect(() => {
    if (mode === "confirm-approve" && !canApprove) setMode("idle");
    if (mode === "confirm-reject" && !canReject) setMode("idle");
  }, [mode, canApprove, canReject]);

  async function submit(kind: "approve" | "reject") {
    setMode("busy");
    setError(null);
    setDone(null);
    try {
      const res =
        kind === "approve"
          ? shares === p.shares
            ? await api.approve(p.id, note.trim() || undefined)
            : await api.approve(p.id, note.trim() || undefined, shares)
          : await api.reject(p.id, note.trim() || undefined);
      setDone(kind === "approve" ? `Approved. Status is now ${res.status}.` : `Rejected. Status is now ${res.status}.`);
      setNote("");
      onDecided(res);
    } catch (e) {
      const c = conflictOf(e);
      if (c) {
        setError(explainConflict(c.error, c.status, c.message, p));
        await onRefresh();
      } else {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      setMode("idle");
    }
  }

  if (shadow) {
    return (
      <section className="card decision" aria-labelledby="decide-h">
        <h2 id="decide-h">Decision</h2>
        <Notice title="Shadow signal">
          Logged for research only. Shadow signals are never tradable and cannot be approved.
          {typeof p.trail?.shadow_reason === "string" && (
            <p className="small">
              Why shadow: <span className="mono">{p.trail.shadow_reason}</span>
            </p>
          )}
        </Notice>
      </section>
    );
  }

  return (
    <section className="card decision" aria-labelledby="decide-h">
      <h2 id="decide-h">Decision</h2>
      {p.status === "PROPOSED" && (
        <p className="muted">
          Expires in <Countdown expiresAt={p.expires_at} active />
        </p>
      )}
      {error && (
        <Notice kind="warn" title="Not applied">
          {error}
        </Notice>
      )}
      {done && <Notice title={done}>Paper trading: approving does not move real money.</Notice>}

      {(canApprove || canReject) && mode !== "confirm-approve" && mode !== "confirm-reject" && (
        <>
          <label htmlFor={noteId} className="block">
            Note <span className="muted">(optional; for a rejection this is the reason that goes in the journal)</span>
          </label>
          <textarea id={noteId} value={note} maxLength={2000} rows={2} onChange={(e) => setNote(e.target.value)} />
        </>
      )}

      {mode === "confirm-approve" ? (
        <div className="confirm" role="alertdialog" aria-labelledby="confirm-approve-h" aria-describedby="confirm-approve-d">
          <h3 id="confirm-approve-h">
            Approve {p.side.toLowerCase() === "long" ? "BUY" : "SELL SHORT"} {shares} {p.symbol}?
          </h3>
          <div id="confirm-approve-d">
            <p>
              Entry {price(p.entry)} · stop {price(p.stop)} · target {price(p.target)}
            </p>
            <p>
              <label htmlFor={sharesId}>Shares </label>
              <input
                id={sharesId}
                type="number"
                min={1}
                max={p.shares}
                step={1}
                value={sharesText}
                onChange={(e) => setSharesText(e.target.value)}
                aria-invalid={!sharesValid}
                style={{ width: "6em" }}
              />{" "}
              <span className="muted small">
                {sharesValid ? `up to ${p.shares} (risk-sized)` : `enter a whole number from 1 to ${p.shares}`}
              </span>
            </p>
            <p className="max-loss">
              Max loss if stopped: <strong>{money(loss)}</strong>{" "}
              <span className="muted">
                ({shares} shares × {price(rps, 4)} risk/share)
              </span>
            </p>
            <p className="muted small">Paper account, fake money. Slippage can make the real loss larger.</p>
          </div>
          <div className="btn-row">
            <button ref={confirmRef} className="btn btn-approve" disabled={!sharesValid} onClick={() => void submit("approve")}>
              Confirm approve
            </button>
            <button className="btn" onClick={() => setMode("idle")}>
              Cancel
            </button>
          </div>
        </div>
      ) : mode === "confirm-reject" ? (
        <div className="confirm" role="alertdialog" aria-labelledby="confirm-reject-h">
          <h3 id="confirm-reject-h">Reject {p.symbol}?</h3>
          <p>Reason: {note.trim() || <span className="muted">no reason given</span>}</p>
          <div className="btn-row">
            <button ref={confirmRef} className="btn btn-reject" onClick={() => void submit("reject")}>
              Confirm reject
            </button>
            <button className="btn" onClick={() => setMode("idle")}>
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <div className="btn-row">
          <button className="btn btn-approve" disabled={!canApprove || mode === "busy"} onClick={() => setMode("confirm-approve")}>
            Approve…
          </button>
          <button className="btn btn-reject" disabled={!canReject || mode === "busy"} onClick={() => setMode("confirm-reject")}>
            Reject…
          </button>
        </div>
      )}
      {!canApprove && !canReject && !done && (
        <p className="muted small">
          No decision possible: this proposal is {p.status.toLowerCase()}
          {p.decided_at ? ` (decided ${dateTimeET(p.decided_at)})` : ""}.
        </p>
      )}
    </section>
  );
}
