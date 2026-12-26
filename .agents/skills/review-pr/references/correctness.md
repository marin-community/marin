# Assess correctness

Review the complete change at the supplied head against the shared review
standard. Work independently of other assessments. Read the title and body
as claims to verify. Use the trusted root and scoped instructions, including
testing guides when tests change.

1. Trace each changed behavior from real callers through the implementation
   to its observable result. Compare against the merge base with the same
   inputs. Follow updated interfaces across packages and check unchanged
   consumers, critical defaults, planning and dry-run paths, and serialized
   data.
2. Check success, partial failure, cancellation, retries, and cleanup where
   relevant. Verify error and state transitions across processes. Can a
   timeout become a successful result, or a retry repeat a side effect?
   Trace status mappings for failures encoded as valid zero or empty values.
3. Inspect changed tests, fixtures, and existing CI results. Check which
   paths actually ran. Trace skipped tests through their fixtures and
   parameters to catch failures before the assertion. Apply `TESTING.md`
   to identify redundant tests, input echoes, and mocks that bypass the
   changed contract. Name the behavior each regression test protects.
4. Check that linked artifacts, documentation, and the PR description match
   the implementation. Flag unsupported claims separately from defects.

Return each introduced defect with a changed file and line, a concrete
trigger, the observed or deduced result, the expected behavior, evidence,
and a correction. Use `bug`, `instruction-following`, or `maintainability`.
Report unverified material behavior separately. Send any suspected security
impact to the parent for reconciliation after the independent passes.
