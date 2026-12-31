# Grading modes

Each `grade_*.py` module implements a shared grading contract used by `verifyit.grade`, `verifyit.candidate.grade_candidate`, or a direct candidate API. The modes cover exact and numeric answers, structured formats, program tests, model judges, and script verdicts. They return the common `Reward` status: scored, invalid task, or infrastructure error.

Add a shared mode when multiple tasks need the same grading behavior. A scorer specific to one dataset belongs with that dataset's declaration as a grade script that ships the source's vendored scorer, not here. A source scorer shared by registered modes lives beside them as a normal module (see `modes/ifeval.py`, `modes/reasoning_gym_scorers.py` and `modes/cascade_scorers/`), imported by its `grade_*.py` mode.

Register a mode in `spec.MODE_DESCRIPTORS` with its spec type and module name.
The module exposes `grade(spec, tests_dir, workspace)` for file grading. An
optional `CandidateEntrypoints` names its validator and extracted-answer grader;
its presence admits the mode to `candidate_spec` and `grade_candidate`. Modules
load on first use so optional grading dependencies remain optional. `Mode` and
the `Spec` union remain explicit declarations for static typing.
