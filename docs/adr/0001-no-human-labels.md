# 1. Benchmarks without human labels

**Decision.** Questions are written from the documentation. Retrieval is scored by provenance; answers are scored only
where the code proves them (signature defaults, defaults one "See Also" hop away, parameters that do not exist).

**Why.** A docs assistant meets a new customer's documentation on day one; nobody has labelled it. Provenance is cheap
and always available but only says where the answer lives. Code-verifiable questions are fewer but exact, so they are
the yardstick for everything that cannot be checked: the judges and the provenance metric itself.

**Cost.** Questions come from templates and paraphrases, not from real users; phrasing is narrower than real traffic.
