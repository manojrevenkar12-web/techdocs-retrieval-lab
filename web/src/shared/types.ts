export type Metrics = Record<string, number>;

export interface Judge {
  precision: number;
  recall: number;
  kappa: number;
  tau_vs_truth: number;
  estimated: Record<string, number>;
  true: Record<string, number>;
  inflation: Record<string, number>;
}

export interface Example {
  id: string;
  tier: string;
  lib: string;
  text: string;
  answer: string | null;
  gold: string | null;
  systems: Record<string, { rank: number | null; correct: boolean; abstained: boolean }>;
}

export interface Summary {
  systems: Record<string, Metrics>;
  judges: Record<string, Judge>;
  tiers: Record<string, number>;
  silver_vs_verified_tau: number;
  examples: Example[];
  docs: number;
  questions: number;
  train_questions: number;
  adapt_questions: number;
  seeds: number[];
}

export interface Claim { id: string; claim: string; passed: boolean; value: number | null; against: number | null }

export interface Report {
  primary: "held-out" | "dev";
  dev: Summary;
  heldout: Summary | null;
  claims: Claim[];
}
