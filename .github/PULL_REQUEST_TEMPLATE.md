<!--
See docs/dev-guide/writing-style/pull-requests.md for the prose rules.

Use the three headings below. Keep the measured results, constraints, and
caveats a future reader needs; length follows useful content rather than a fixed
limit. Do not add other headings, an implementation inventory, checkboxes,
attribution, or validation narration. If an issue exists, end with
"Fixes #NNNN" or "Part of #NNNN".

Example:

## Context

Math tasks need longer derivations for correct answers, so the loss must not
over-weight short responses.

## Before

DAPO normalized the loss for each example separately. Per-example
normalization over-weights short responses, hurting math tasks where correct
answers need longer derivations.

## After

Normalize DAPO loss over all response tokens instead of normalizing each
example separately.

Fixes #1234
-->

## Context

<!-- Why the change exists: the problem, constraint, or goal. -->

## Before

<!-- The behavior before the change: the concrete symptom, error, or measurement. -->

## After

<!-- The behavior after the change: results, caveats, and choices to review. -->
