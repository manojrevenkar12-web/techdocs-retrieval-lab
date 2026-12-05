# 4. Pre-registered claims, held-out libraries run once

**Decision.** Claims live in `configs/evals.yml`, committed with the dev results before pandas, scikit-learn and
SQLAlchemy are scored. `trl heldout` writes a lock of every decision file; `trl check` fails if one changes.

**Why.** It is easy to tune a lab until it agrees with you. Broken claims are reported, not re-run.
