import { motion, useReducedMotion } from "framer-motion";
import { useState } from "react";
import type { Summary } from "../../shared/types";
import { FAMILY, LABEL, SYSTEMS, num, pct } from "../../shared/format";
import styles from "./Systems.module.css";

const MEASURES: { key: string; label: string; note: string; percent: boolean; lowerBetter?: boolean }[] = [
  { key: "verifiable_acc", label: "Verified accuracy", note: "Default values, two-hop questions and questions with no answer, checked against the code.", percent: true },
  { key: "wrong_answer_rate", label: "Wrong answers", note: "Answered, and wrong. An abstention is not counted here.", percent: true, lowerBetter: true },
  { key: "described_r1", label: "Found it, no name given", note: "The right document first, when the question describes a function without naming it.", percent: true },
  { key: "multi_hop_acc", label: "Two-hop answers", note: "The default of a parameter on a function the first function's docs point to.", percent: true },
  { key: "p95_ms", label: "Slowest 5%", note: "95th-percentile time to retrieve, on two CPU cores.", percent: false, lowerBetter: true },
];

/** One measure at a time; every system on the same axis, labelled, with the spread across training seeds. */
export function Systems({ s, set }: { s: Summary; set: string }) {
  const reduce = useReducedMotion();
  const [key, setKey] = useState(MEASURES[0].key);
  const m = MEASURES.find((x) => x.key === key)!;
  const values = SYSTEMS.map((name) => ({ name, v: s.systems[name]?.[key] ?? 0, sd: s.systems[name]?.[`${key}_sd`] }));
  const max = m.percent ? 1 : Math.max(...values.map((x) => x.v)) * 1.1 || 1;
  const fmt = (v: number) => (m.percent ? pct(v, 1) : `${num(v, 0)} ms`);

  return (
    <figure className={styles.wrap} aria-label="Systems compared">
      <fieldset className={styles.picker}>
        <legend>Measure ({set} libraries)</legend>
        {MEASURES.map((x) => (
          <label key={x.key} className={x.key === key ? styles.on : undefined}>
            <input type="radio" name="measure" checked={x.key === key} onChange={() => setKey(x.key)} />
            {x.label}
          </label>
        ))}
      </fieldset>
      <p className={styles.note}>{m.note}{m.lowerBetter ? " Lower is better." : ""}</p>
      <ul className={styles.rows}>
        {values.map(({ name, v, sd }) => (
          <li key={name} className={styles.row} data-testid={`row-${name}`}>
            <span className={styles.name}>{LABEL[name]}</span>
            <span className={styles.track}>
              {sd !== undefined && sd > 0 && (
                <span className={styles.whisker} style={{ left: `${Math.max(0, (v - sd) / max) * 100}%`, width: `${(2 * sd / max) * 100}%` }} />
              )}
              <motion.span
                className={`${styles.dot} ${styles[FAMILY[name]]}`}
                initial={false}
                animate={{ left: `${Math.min(1, v / max) * 100}%` }}
                transition={{ duration: reduce ? 0 : 0.28, ease: [0.2, 0, 0, 1] }}
              />
            </span>
            <span className={styles.value}>{fmt(v)}</span>
          </li>
        ))}
      </ul>
      <ul className={styles.key} aria-label="Families">
        <li><span className={`${styles.sw} ${styles.lexical}`} />lexical</li>
        <li><span className={`${styles.sw} ${styles.dense}`} />dense, trained here</li>
        <li><span className={`${styles.sw} ${styles.combined}`} />combined</li>
        <li><span className={styles.whiskerKey} />spread across {s.seeds.length} seeds</li>
      </ul>
    </figure>
  );
}
