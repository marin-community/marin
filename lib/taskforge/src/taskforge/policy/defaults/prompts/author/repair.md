Repair the existing task after {kind}:

{detail}

The task came from another source, without a proposal. The workspace contains `original_task.json` (the unmodified source task), `task.json` (the current draft), `controls.json` (which may be an empty list), and task resources. Inspect them, check for any genuine defects in the prompt, reference answer, grader, or environment, address these findings, and write the complete revised `task.json` and `controls.json`. Preserve the original task in `original_task.json` and make only the minimal surgical edits needed to fix real defects; do not rewrite, expand, harden, or replace the task to chase a solver pass rate. A submission needs at least one control: write controls that test the grader, and use `grade` to check them before submitting.

Full validation evidence is stored in `.validation/*.json` under the working directory. Read selected fields or byte ranges rather than dumping entire evidence files into tool output.
