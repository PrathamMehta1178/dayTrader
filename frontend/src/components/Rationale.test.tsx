import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import Rationale, { sourceLabel } from "./Rationale";

describe("Rationale", () => {
  it("shows a pending note until the explanation exists", () => {
    render(<Rationale text={null} />);
    expect(screen.getByText(/Explanation pending/)).toBeInTheDocument();
    expect(screen.queryByText("LLM")).not.toBeInTheDocument();
  });

  it("tags an LLM explanation", () => {
    render(<Rationale text={"MSFT long at 10:25 ET.\n\nRisks to watch:\n- max loss $181.72"} meta={{ source: "llm", model: "qwen2.5:7b", latency_ms: 24000 }} />);
    expect(screen.getByText("LLM")).toHaveAttribute("title", expect.stringContaining("qwen2.5:7b in 24.0 s"));
    expect(screen.getByText(/Risks to watch/)).toBeInTheDocument();
  });

  it("tags the template and says why the LLM was not used", () => {
    render(<Rationale text="MSFT long at 10:25 ET." meta={{ source: "template", fallback_reason: "ollama call failed" }} />);
    expect(screen.getByText("template")).toHaveAttribute("title", expect.stringContaining("ollama call failed"));
  });

  it("treats a rationale without metadata (older rows, demo data) as template", () => {
    expect(sourceLabel(undefined).label).toBe("template");
  });
});
