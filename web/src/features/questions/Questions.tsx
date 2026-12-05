import { useState } from "react";
import type { Summary } from "../../shared/types";
import { LABEL, TIER_LABEL } from "../../shared/format";
import styles from "./Questions.module.css";

const SHOW = ["bm25", "hybrid_rerank", "agent", "agent_unchecked"];

/** Real benchmark questions, one tier at a time, with what each system did. */
export function Questions({ s }: { s: Summary }) {
  const tiers = Object.keys(TIER_LABEL).filter((t) => s.examples.some((e) => e.tier === t));
  const [tier, setTier] = useState(tiers[0]);
  const list = s.examples.filter((e) => e.tier === tier);
  return (
    <div className={styles.wrap}>
      <div role="tablist" aria-label="Question tiers" className={styles.tabs}>
        {tiers.map((t) => (
          <button key={t} role="tab" aria-selected={t === tier} className={t === tier ? styles.on : undefined} onClick={() => setTier(t)}>
            {TIER_LABEL[t]} <span className={styles.count}>{s.tiers[t]}</span>
          </button>
        ))}
      </div>
      {list.length === 0 ? (
        <p className={styles.empty}>No example questions in this tier.</p>
      ) : (
        <ol className={styles.list} role="tabpanel">
          {list.map((e) => (
            <li key={e.id}>
              <p className={styles.q}>{e.text}</p>
              <p className={styles.meta}>{e.lib}{e.answer ? <> · answer from the code: <code>{e.answer}</code></> : e.tier === "unanswerable" ? " · right answer: abstain" : ""}</p>
              <ul className={styles.outcomes}>
                {SHOW.map((x) => {
                  const o = e.systems[x];
                  if (!o) return null;
                  const word = o.correct ? (o.abstained ? "Abstained, right" : "Right") : o.abstained ? "Abstained, wrong" : "Wrong";
                  return (
                    <li key={x} className={o.correct ? styles.right : o.abstained ? styles.abstain : styles.wrong}>
                      <span className={styles.sys}>{LABEL[x]}</span><span>{word}</span>
                    </li>
                  );
                })}
              </ul>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
