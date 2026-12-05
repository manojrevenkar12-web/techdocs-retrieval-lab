import { useState } from "react";
import { useJSON } from "../shared/useJSON";
import { EmptyState, ErrorState, Skeleton } from "../shared/states";
import type { Report } from "../shared/types";
import { pct } from "../shared/format";
import { Systems } from "../features/systems/Systems";
import { Judges } from "../features/judges/Judges";
import { Questions } from "../features/questions/Questions";
import { Claims } from "../features/claims/Claims";
import styles from "./App.module.css";

export function App() {
  const [state, retry] = useJSON<Report>("data/report.json", (d) => !d.dev);
  const [set, setSet] = useState<"held-out" | "dev">("held-out");
  return (
    <div className={styles.page}>
      <header className={styles.top}>
        <span className={styles.mark}>techdocs-retrieval-lab</span>
        <nav aria-label="Sections">
          <a href="#systems">Systems</a>
          <a href="#judges">Judges</a>
          <a href="#questions">Questions</a>
          <a href="#claims">Claims</a>
        </nav>
      </header>
      <main>
        {state.status === "loading" && <Skeleton label="Loading the report" />}
        {state.status === "error" && <ErrorState message={state.message} onRetry={retry} />}
        {state.status === "empty" && (
          <EmptyState title="No results yet">Run <code>trl dev</code> and <code>trl report</code>, then reload.</EmptyState>
        )}
        {state.status === "ready" && <Loaded r={state.data} set={state.data.heldout ? set : "dev"} onSet={setSet} />}
      </main>
    </div>
  );
}

function Loaded({ r, set, onSet }: { r: Report; set: "held-out" | "dev"; onSet: (s: "held-out" | "dev") => void }) {
  const s = set === "held-out" && r.heldout ? r.heldout : r.dev;
  const a = s.systems.agent;
  const u = s.systems.agent_unchecked;
  const best = s.judges.symbol_consistency;
  const model = s.judges.cross_encoder;
  return (
    <>
      <section className={styles.hero}>
        <h1 className={styles.h1}>Which answers can a docs assistant trust when nobody has labelled the questions?</h1>
        <p className={styles.lede}>
          {s.questions.toLocaleString("en-GB")} questions written from {s.docs.toLocaleString("en-GB")} real library docs, with no human labels.
          Where the code itself proves the answer, the agent is right {pct(a.verifiable_acc)} of the time and wrong {pct(a.wrong_answer_rate)};
          without one check on which function the question names, it is wrong {pct(u.wrong_answer_rate)}. A structural judge agrees with the
          truth at κ {best?.kappa.toFixed(2)}; the cross-encoder judging as a model, at κ {model?.kappa.toFixed(2)}.
        </p>
        {r.heldout && (
          <div role="radiogroup" aria-label="Libraries" className={styles.toggle}>
            {(["held-out", "dev"] as const).map((x) => (
              <button key={x} role="radio" aria-checked={set === x} className={set === x ? styles.toggleOn : undefined} onClick={() => onSet(x)}>
                {x === "held-out" ? "Held-out libraries" : "Dev libraries"}
              </button>
            ))}
          </div>
        )}
      </section>
      <section id="systems" className={styles.section}>
        <h2>Nine ways to answer the same questions</h2>
        <Systems s={s} set={set} />
      </section>
      <section id="judges" className={styles.section}>
        <h2>Judges that never see the answer</h2>
        <Judges s={s} />
      </section>
      <section id="questions" className={styles.section}>
        <h2>The questions</h2>
        <Questions s={s} />
      </section>
      <section id="claims" className={styles.section}>
        <h2>What we said would happen</h2>
        {set === r.primary ? <Claims claims={r.claims} set={set} /> : (
          <EmptyState title="Claims are judged on held-out libraries">Switch to held-out libraries to see which claims held.</EmptyState>
        )}
      </section>
      <footer className={styles.foot}>
        <p>Models are small and trained from scratch here on two CPU cores; no pretrained weights. Questions are synthetic, written from the docs; see the README for limits.</p>
      </footer>
    </>
  );
}
