export const SYSTEMS = ["bm25", "dense_self", "dense_ft", "dense_ft_hn", "dense_adapted", "hybrid", "hybrid_rerank", "agent", "agent_unchecked"] as const;

export const LABEL: Record<string, string> = {
  bm25: "BM25",
  dense_self: "Dense, self-supervised",
  dense_ft: "Dense, + synthetic questions",
  dense_ft_hn: "Dense, + hard negatives",
  dense_adapted: "Dense, + label-free adaptation",
  hybrid: "Hybrid (BM25 + dense)",
  hybrid_rerank: "Hybrid + cross-encoder",
  agent: "Agent (links, parameter search)",
  agent_unchecked: "Agent, reader without symbol check",
};

export const FAMILY: Record<string, "lexical" | "dense" | "combined"> = {
  bm25: "lexical", dense_self: "dense", dense_ft: "dense", dense_ft_hn: "dense", dense_adapted: "dense",
  hybrid: "combined", hybrid_rerank: "combined", agent: "combined", agent_unchecked: "combined",
};

export const JUDGE_LABEL: Record<string, string> = {
  overlap: "Word overlap with the cited doc",
  agreement: "Two systems agree",
  cross_encoder: "Cross-encoder (a model judging)",
  symbol_consistency: "Symbol and parameter check",
};

export const TIER_LABEL: Record<string, string> = {
  named: "Names the function", default: "Default value", described: "Describes it, no name",
  multi_hop: "Two hops via See Also", unanswerable: "No answer exists",
};

export function pct(v: number | undefined, digits = 0): string {
  return v === undefined ? "–" : `${(v * 100).toFixed(digits)}%`;
}

export function num(v: number | undefined, digits = 2): string {
  return v === undefined ? "–" : v.toFixed(digits);
}
