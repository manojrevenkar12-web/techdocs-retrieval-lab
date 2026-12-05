# 2. Small models trained from scratch, in the open

**Decision.** The bi-encoder (hashed words and character trigrams) and the cross-encoder (two-layer transformer with a
query-match flag) are trained here on two CPU cores, from nothing.

**Why.** The workspace that built this cannot reach a model hub, and training from scratch makes every gain visible:
self-supervision, synthetic questions, hard negatives and label-free adaptation each add a measured step. With a
pretrained encoder the absolute numbers would rise; the comparisons and the evaluation method stay the same.
