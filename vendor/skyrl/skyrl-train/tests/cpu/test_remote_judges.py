from types import SimpleNamespace

import pytest
from marinskyrl.runtime_options import RemoteJudgeSettings
from rolloutengine.test_support import arithmetic_task, rollout_spec
from skyrl_train.rollouts import remote_judges
from skyrl_train.rollouts.remote_judges import RemoteJudges
from taskcompendium.grader import verifyit_package
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec

HOSTED = {"base_url": "https://judge.example.org/v1", "api_key_env": "HOSTED_JUDGE_KEY"}
CLUSTER = {"base_url": "iris:///serve/judge", "api_key_env": "CLUSTER_JUDGE_KEY"}


def judged(model: str):
    judge = JudgeSpec(rubric=RUBRIC_CHECKLIST, criteria=("Is it right?",), model=model)
    return rollout_spec(arithmetic_task(grader=verifyit_package(judge).grader))


@pytest.mark.asyncio
async def test_each_task_gets_its_judge_models_server_at_its_current_address(monkeypatch):
    monkeypatch.setenv("HOSTED_JUDGE_KEY", "hosted")
    monkeypatch.setenv("CLUSTER_JUDGE_KEY", "cluster")
    addresses = {"/serve/judge": "http://10.0.0.1:8000"}
    client = SimpleNamespace(resolve_endpoint=addresses.__getitem__)
    monkeypatch.setattr(remote_judges, "iris_ctx", lambda: SimpleNamespace(client=client))
    judges = RemoteJudges.from_environment(
        RemoteJudgeSettings.from_config({**HOSTED, "by_model": {"lab/judge": CLUSTER}})
    )
    specs = [judged("lab/judge"), judged("other/judge"), rollout_spec(arithmetic_task())]

    before = [spec.judge_connection for spec in await judges.attach(specs)]
    addresses["/serve/judge"] = "http://10.0.0.2:8000"
    after = [spec.judge_connection for spec in await judges.attach(specs)]

    assert [(c.base_url, c.api_key) if c else None for c in before] == [
        ("http://10.0.0.1:8000/v1", "cluster"),
        ("https://judge.example.org/v1", "hosted"),
        None,
    ]
    assert after[0].base_url == "http://10.0.0.2:8000/v1"


@pytest.mark.parametrize("base_url", ["judge.example.org/v1", "iris:///", "iris://serve/judge"])
def test_a_judge_url_without_a_host_or_endpoint_name_is_rejected(base_url):
    with pytest.raises(ValueError, match="base_url"):
        RemoteJudgeSettings.from_config({**HOSTED, "base_url": base_url})
