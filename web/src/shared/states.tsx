import styles from "./states.module.css";

export function Skeleton({ label }: { label: string }) {
  return (
    <div className={styles.skeleton} aria-busy="true" aria-label={label} role="status">
      <div className={styles.bar} style={{ width: "40%" }} />
      <div className={styles.grid} />
      <div className={styles.bar} style={{ width: "70%" }} />
      <div className={styles.bar} style={{ width: "55%" }} />
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div className={styles.error} role="alert">
      <h2>The report did not load</h2>
      <p>{message}. Run <code>bin/forge report</code> and serve <code>data/report.json</code> next to the console.</p>
      <button className={styles.button} onClick={onRetry}>Try again</button>
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className={styles.empty}>
      <h2>{title}</h2>
      <p>{children}</p>
    </div>
  );
}
