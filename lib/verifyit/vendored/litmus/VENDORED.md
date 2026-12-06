# Litmus answer scorer

The adapter ships the pure answer extraction and reward functions from NVIDIA's [Apache-2.0 Litmus
verifier](https://github.com/NVIDIA-NeMo/Gym/blob/e87f88065db6105548194e1f12feea720c129cca/resources_servers/litmus_agent/app.py).
The family lives under `lib/verifyit/vendored/litmus/` (see `verifyit.vendored.vendored_path`): the
scorers are grader resources with flat staged-path imports, not importable modules, so they stay out
of the published wheel and the staged grading runtime. The registered `litmus` verifyit mode
(`verifyit.modes.grade_litmus`) stages them below a task's `tests/scorers/` and loads them from there
at grade time, reading the row's extraction and reward contract and the final text response. Metrics,
transport types and the optional sandbox service stay in NeMo Gym. Both release splits contain
direct-answer requests.
