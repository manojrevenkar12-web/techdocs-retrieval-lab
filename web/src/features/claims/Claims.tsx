import type { Claim } from "../../shared/types";
import styles from "./Claims.module.css";

/** Pre-registered claims as they came out; broken ones stay on the page. */
export function Claims({ claims, set }: { claims: Claim[]; set: string }) {
  const held = claims.filter((c) => c.passed).length;
  return (
    <div className={styles.wrap}>
      <p className={styles.summary}><strong>{held} of {claims.length}</strong> claims hold on {set} libraries, registered before those libraries were run.</p>
      <ul className={styles.list}>
        {claims.map((c) => (
          <li key={c.id} className={c.passed ? styles.holds : styles.broken} data-testid={`claim-${c.id}`}>
            <span className={styles.mark} aria-hidden="true">{c.passed ? "✓" : "✕"}</span>
            <span className={styles.status}>{c.passed ? "Holds" : "Broken"}</span>
            <span>{c.claim}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
