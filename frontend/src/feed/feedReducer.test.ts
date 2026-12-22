import { describe, expect, it } from "vitest";
import { summary } from "../test/fixtures";
import { feedReducer, initialFeed, selectFeed, type FeedState, type FeedView } from "./feedReducer";

const view: FeedView = { showShadow: false, sort: "time", filter: "all" };

function loaded(...items: ReturnType<typeof summary>[]): FeedState {
  return feedReducer(initialFeed, { type: "loaded", items });
}

describe("feedReducer", () => {
  it("inserts a created proposal and marks it fresh", () => {
    const s = feedReducer(loaded(), { type: "event", event: { type: "proposal.created", proposal: summary({ id: 7 }) }, now: 123 });
    expect(Object.keys(s.byId)).toEqual(["7"]);
    expect(s.fresh[7]).toBe(123);
  });

  it("updates an existing proposal in place on proposal.updated", () => {
    const s0 = loaded(summary({ id: 1, status: "PROPOSED", last_audit_id: 1 }));
    const s1 = feedReducer(s0, {
      type: "event",
      event: { type: "proposal.updated", proposal: summary({ id: 1, status: "APPROVED", last_audit_id: 2 }) },
    });
    expect(s1.byId[1].status).toBe("APPROVED");
    expect(s1.fresh[1]).toBeUndefined(); // updates do not re-animate
  });

  it("ignores a stale event that arrives after a newer state", () => {
    const s0 = loaded(summary({ id: 1, status: "REJECTED", last_audit_id: 5 }));
    const s1 = feedReducer(s0, {
      type: "event",
      event: { type: "proposal.updated", proposal: summary({ id: 1, status: "PROPOSED", last_audit_id: 3 }) },
    });
    expect(s1).toBe(s0);
  });

  it("applies same-audit-id updates (e.g. rationale added)", () => {
    const s0 = loaded(summary({ id: 1, has_rationale: false, last_audit_id: 1 }));
    const s1 = feedReducer(s0, {
      type: "event",
      event: { type: "proposal.updated", proposal: summary({ id: 1, has_rationale: true, last_audit_id: 1 }) },
    });
    expect(s1.byId[1].has_rationale).toBe(true);
  });

  it("an update for an unknown id inserts it without the fresh flag", () => {
    const s = feedReducer(loaded(), { type: "event", event: { type: "proposal.updated", proposal: summary({ id: 9 }) } });
    expect(s.byId[9]).toBeDefined();
    expect(s.fresh[9]).toBeUndefined();
  });

  it("settle clears the fresh flag", () => {
    const s0 = feedReducer(loaded(), { type: "event", event: { type: "proposal.created", proposal: summary({ id: 3 }) } });
    expect(feedReducer(s0, { type: "settle", id: 3 }).fresh[3]).toBeUndefined();
  });

  it("a REST reload does not overwrite a newer websocket state", () => {
    const s0 = loaded(summary({ id: 1, status: "APPROVED", last_audit_id: 2 }));
    const s1 = feedReducer(s0, { type: "loaded", items: [summary({ id: 1, status: "PROPOSED", last_audit_id: 1 })] });
    expect(s1.byId[1].status).toBe("APPROVED");
  });
});

describe("selectFeed", () => {
  const t = (m: number) => new Date(Date.UTC(2026, 4, 15, 14, m)).toISOString();
  const s = loaded(
    summary({ id: 1, created_at: t(1), ml_score: 0.5 }),
    summary({ id: 2, created_at: t(2), ml_score: null, status: "REJECTED" }),
    summary({ id: 3, created_at: t(3), ml_score: 0.9, status: "SHADOW" }),
    summary({ id: 4, created_at: t(4), ml_score: 0.1 }),
  );
  const ids = (v: Partial<FeedView>) => selectFeed(s, { ...view, ...v }).map((p) => p.id);

  it("hides shadow signals by default, newest first", () => {
    expect(ids({})).toEqual([4, 2, 1]);
  });
  it("shows shadow signals when asked", () => {
    expect(ids({ showShadow: true })).toEqual([4, 3, 2, 1]);
  });
  it("sorts by score with nulls last", () => {
    expect(ids({ sort: "score" })).toEqual([1, 4, 2]);
  });
  it("filters pending and decided", () => {
    expect(ids({ filter: "pending" })).toEqual([4, 1]);
    expect(ids({ filter: "decided", showShadow: true })).toEqual([2]);
  });
});
