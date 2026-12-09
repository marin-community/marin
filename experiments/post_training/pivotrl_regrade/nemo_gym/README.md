# NeMo Gym pivot verifiers

Unmodified copies of three files from [NVIDIA-NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym) at commit
`dae434f` (2026-12-08), Apache-2.0:

| File here | Upstream path |
| --- | --- |
| `swe_pivot_app.py` | `resources_servers/swe_pivot/app.py` |
| `verification_utils.py` | `resources_servers/single_step_tool_use_with_argument_comparison/common/verification_utils.py` |
| `rubrics_v4.txt` | `resources_servers/terminus_judge/prompt_templates/rubrics_v4.txt` |

`../regrade.py` loads the two modules by path and calls their verification functions. `../terminal_judge.py` sends
the rubric to the judge for each terminal reply the string step leaves undecided.
