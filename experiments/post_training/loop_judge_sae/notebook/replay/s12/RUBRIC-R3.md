# §12 RUBRIC R3 — FROZEN (v2, post-audit)

Per-category confidence thresholds applied post-hoc to R0's stored §11 confidences (no prompt change, no new calls). tau_looping and tau_rambling tuned on DEV only (s12/r3_tuning.json); tau_off_policy tuned after the off-policy repair gate passes, on DEV, against the repaired reference. Charging rule: flag counts only when flag AND confidence >= tau.

v2, regenerated 2026-11-30 after the audit finding
(4da52e1162173c88520ae8b8c8fe913b): v1 exemplars/wording defects fixed
(R4 outcome-visibility wording, R8 category count, R5 exemplar policy).
No R3 measurement call has ever run. The prompt text below is verbatim what
the judge receives. SHA-256 of this file is recorded in the §12 results.
Fail-closed: an unscorable or parse-failed call counts as unflagged.
Temperature 0. GLM-5.3-Flash fixed. Contexts are built with the
reasoning-faithful serializer (trace_context.py).

```
R3 makes no model call; this file pins the rule, grid {0.0, 0.5, 0.6, 0.7, 0.8, 0.9}, objective (maximize DEV precision subject to recall >= 0.50 and pass-FF <= 0.01, tie-break higher recall) and the selected thresholds.
```
