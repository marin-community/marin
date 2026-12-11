# VerifyIT tests

Run the package tests from the repository root with `uv run --project lib/verifyit --group test pytest lib/verifyit/tests`, or from `lib/verifyit` with `uv run --group test pytest tests`. Keep the repository's default pytest marker selection when running mixed suites.

`verifyit.test_support` holds trusted scorer functions used by subprocess tests and the answer and contract staging helpers of the mode tests. `verifyit.execution.worker` reimports the scorers by module name in its child process, including when tests run from the repository root.
