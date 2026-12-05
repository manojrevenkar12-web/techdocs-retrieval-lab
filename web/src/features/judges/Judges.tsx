import { useState } from "react";
import type { Summary } from "../../shared/types";
import { JUDGE_LABEL, LABEL, SYSTEMS, num, pct } from "../../shared/format";
import styles from "./Judges.module.css";

/** How far to trust a judge that never sees the right answer: checked on questions whose answers the code proves. */
export function Judges({ s }: { s: Summary }) {
  const names = Object.keys(s.judges);
  const [pick, setPick] = useState(names.includes("symbol_consistency") ? "symbol_consistency" : names[0]);
  const j = s.judges[pick];
  return (
    <div className={styles.wrap}>
      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <caption>Each judge scored every answer without the right answer; the code then said who was right</caption>
          <thead>
            <tr><th scope="col">Judge</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">Agreement (κ)</th><th scope="col">Ranks systems right (τ)</th></tr>
          </thead>
          <tbody>
            {names.map((n) => (
              <tr key={n} className={n === pick ? styles.picked : undefined}>
                <th scope="row">
                  <button className={styles.pick} aria-pressed={n === pick} onClick={() => setPick(n)}>{JUDGE_LABEL[n] ?? n}</button>
                </th>
                <td>{pct(s.judges[n].precision)}</td>
                <td>{pct(s.judges[n].recall)}</td>
                <td>{num(s.judges[n].kappa)}</td>
                <td>{num(s.judges[n].tau_vs_truth)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figure className={styles.dumbbell} aria-label={`Estimated against true accuracy: ${JUDGE_LABEL[pick] ?? pick}`}>
        <figcaption>{JUDGE_LABEL[pick] ?? pick}: what it estimates for each system (hollow) against verified accuracy (filled)</figcaption>
        <ul>
          {SYSTEMS.filter((x) => j.estimated[x] !== undefined).map((x) => {
            const e = j.estimated[x];
            const t = j.true[x];
            const lo = Math.min(e, t);
            return (
              <li key={x}>
                <span className={styles.sys}>{LABEL[x]}</span>
                <span className={styles.track}>
                  <span className={styles.gap} style={{ left: `${lo * 100}%`, width: `${Math.abs(e - t) * 100}%` }} />
                  <span className={styles.est} style={{ left: `${e * 100}%` }} title={`estimated ${pct(e)}`} />
                  <span className={styles.truth} style={{ left: `${t * 100}%` }} title={`verified ${pct(t)}`} />
                </span>
                <span className={styles.delta}>{e >= t ? "+" : "−"}{pct(Math.abs(e - t))}</span>
              </li>
            );
          })}
        </ul>
      </figure>
    </div>
  );
}
