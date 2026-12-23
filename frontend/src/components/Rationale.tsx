// Plain-English explanation of a proposal (#18), written after the proposal by the local
// LLM (or the deterministic template when Ollama is down or its answer failed the
// number check). The tag says which one wrote it.
import type { ExplanationMeta } from "../api/types";

interface Props {
  text?: string | null;
  meta?: ExplanationMeta | null;
}

export function sourceLabel(meta?: ExplanationMeta | null): { label: string; title: string; kind: "llm" | "template" } {
  if (meta?.source === "llm") {
    return {
      label: "LLM",
      kind: "llm",
      title: `Written by ${meta.model ?? "the local LLM"}${meta.latency_ms ? ` in ${(meta.latency_ms / 1000).toFixed(1)} s` : ""}; every number was checked against the trail.`,
    };
  }
  return {
    label: "template",
    kind: "template",
    title: meta?.fallback_reason ? `Deterministic template (LLM not used: ${meta.fallback_reason})` : "Deterministic template built from the trail",
  };
}

export default function Rationale({ text, meta }: Props) {
  const src = sourceLabel(meta);
  return (
    <section className="card" aria-label="Rationale">
      <h2>
        Rationale{" "}
        {text && (
          <span className={`tag tag-${src.kind}`} title={src.title}>
            {src.label}
          </span>
        )}
      </h2>
      {text ? (
        <p className="rationale">{text}</p>
      ) : (
        <p className="muted">Explanation pending: the local LLM writes it shortly after the proposal.</p>
      )}
      {text && <p className="muted small">The explanation only restates the trail below; it never decides.</p>}
    </section>
  );
}
