<!--
See docs/dev-guide/writing-style/pull-requests.md for the prose rules.

Describe concretely what this PR changed and why that change is necessary.

Distinguish between prior and post-PR behavior, targeting the description at an
engineer familiar with the Marin codebase but not specifically with this
particular area. Use active voice. State the prior behavior or symptom, and how
it was found when known. For a fix, open with the intended behavior, then the
symptom. Headings are optional; Before and After labels can
separate prior and post-PR behavior.

Keep the measured results, constraints, and caveats a future reader needs. The
body is also the squash-merge commit message. Do not add Summary/Changes/Testing
headings, an implementation inventory, checkboxes, attribution, or validation
narration. If an issue exists, end with "Fixes #NNNN" or "Part of #NNNN".

Example:

DAPO loss should weight every response token equally. It previously
normalized the loss for each example separately. Per-example normalization
over-weights short responses, hurting math tasks where correct answers need
longer derivations.

Normalize DAPO loss over all response tokens instead of normalizing each
example separately.

Fixes #1234
-->
