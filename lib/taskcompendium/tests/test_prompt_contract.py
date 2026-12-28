# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The output-contract stage fails a task whose prompt omits what its grader reads."""

import json

import pytest
from verifyit.spec import (
    CsvColumnsSpec,
    JsonSchemaSpec,
    MathProfile,
    MathSpec,
    PytestSpec,
    StdioSpec,
    XmlElementsSpec,
)

from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    JudgeSpec,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.filtering import check_disposition, task_decision
from taskcompendium.pipeline.models import (
    PROMPT_CONTRACT_CHECK,
    CheckStatus,
    Decision,
    Disposition,
    FilterPolicy,
    GraderReadiness,
    ReviewRecord,
    ReviewRubric,
    ReviewStatus,
    TaskAudit,
)
from taskcompendium.pipeline.prompt_contract import (
    QC_CRITERION,
    ContractStatus,
    prompt_contract,
    prompt_contract_check,
    solver_text,
)
from taskcompendium.pipeline.review import completion_body
from taskcompendium.pipeline.source_quality import (
    QualitySample,
    QualitySampleCoverage,
    SourceQualityPolicy,
    SourceQualityStatus,
    quality_exclusion,
    unreviewed_quality_report,
)
from taskcompendium.pipeline.verification import grader_readiness, verify_task
from taskcompendium.runtime.resources import inline_resource

ROW = Source(dataset="fixture", revision="1", row="0", importer_revision="1")
SQL_PROMPT = "Query the orders table and report each customer's total."
SQL_PATH = "/workspace/solution.sql"
SQL_SCRIPT = (
    b'connection = sqlite3.connect("/data/shop.db")\n'
    b'print(connection.execute(open("/workspace/solution.sql").read()).fetchall())\n'
)


def conversation_task(
    prompt: str,
    grader,
    resources: ResourceGroups | None = None,
    *,
    output_paths: tuple[str, ...] = (),
    answer_type=AnswerType.TEXT,
) -> TaskSpec:
    return TaskSpec(
        id="contract-probe",
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=answer_type,
        answer_format=PlainText(),
        grader=grader,
        output_paths=output_paths,
        resources=resources or ResourceGroups(),
        source=ROW,
    )


def script_task(prompt: str, script: bytes = SQL_SCRIPT, *, cwd: str | None = "/workspace") -> TaskSpec:
    """A conversation task whose script grader reads a workspace file the solver must write."""
    grader = ScriptGrader(argv=("python3", "/tests/grade.py"), cwd=cwd, placement=AgentMachine(), answer_path=None)
    return conversation_task(prompt, grader, ResourceGroups(verifier=(inline_resource("grade.py", script),)))


def verifyit_task(prompt: str, spec, *, resources=()) -> TaskSpec:
    package = verifyit_package(spec, resources=tuple(resources))
    return conversation_task(prompt, package.grader, ResourceGroups(verifier=package.resources))


def verifyit_workspace_task(prompt: str, spec, *, resources=()) -> TaskSpec:
    """A workspace task graded by a placed verifyit mode that reads the agent's files."""
    package = verifyit_package(spec, resources=tuple(resources), placement=AgentMachine())
    return conversation_task(
        prompt,
        package.grader,
        ResourceGroups(verifier=package.resources),
        answer_type=AnswerType.WORKSPACE_STATE,
    )


@pytest.mark.parametrize(
    ("prompt", "status"),
    [
        (SQL_PROMPT, ContractStatus.FAIL),
        (f"{SQL_PROMPT} Write the query to solution.sql.", ContractStatus.PASS),
        (f"{SQL_PROMPT} Save the query at {SQL_PATH}.", ContractStatus.PASS),
    ],
)
def test_a_script_grader_must_have_its_workspace_output_named(prompt, status):
    contract = prompt_contract(script_task(prompt))
    assert contract.status is status
    if status is ContractStatus.FAIL:
        assert [item.value for item in contract.missing] == [SQL_PATH]
        assert contract.missing[0].origin == "grader program grade.py"


def test_the_script_grader_names_the_missing_output_in_the_check_detail():
    result = prompt_contract_check(script_task(SQL_PROMPT))
    assert result.check == PROMPT_CONTRACT_CHECK
    assert result.status is CheckStatus.FAIL
    assert SQL_PATH in result.detail


def test_an_environment_instruction_mounted_for_the_agent_names_the_output():
    """A mounted instruction file is text the solver reads, so it satisfies the contract."""
    task = script_task(SQL_PROMPT)
    resources = task.resources.model_copy(
        update={"worker": (inline_resource("README.md", f"Write your query to {SQL_PATH}.\n".encode()),)}
    )
    task = task.model_copy(update={"resources": resources})
    assert SQL_PATH in solver_text(task)
    assert prompt_contract(task).status is ContractStatus.PASS


def test_the_runtime_written_answer_file_is_not_a_solver_output():
    """The runtime stages the captured answer at ``answer_path``, so the prompt need not name it."""
    script = b'print(open("/app/answer.txt").read())\n'
    task = conversation_task(
        "What is the capital of France?",
        ScriptGrader(argv=("python3", "/tests/grade.py"), placement=AgentMachine()),
        ResourceGroups(verifier=(inline_resource("grade.py", script),)),
    )
    contract = prompt_contract(task)
    assert contract.requirements == ()
    assert contract.status is ContractStatus.PASS


def test_a_join_names_the_file_it_reads_in_one_fixed_directory():
    script = b'from pathlib import Path\nprint((Path("/workspace") / "solution.sql").read_text())\n'
    contract = prompt_contract(script_task(SQL_PROMPT, script))
    assert [item.value for item in contract.missing] == [SQL_PATH]


def test_a_directory_variable_join_names_the_file_it_reads():
    script = b'from pathlib import Path\nbase = Path("/workspace")\nprint((base / "solution.sql").read_text())\n'
    contract = prompt_contract(script_task(SQL_PROMPT, script))
    assert [item.value for item in contract.missing] == [SQL_PATH]


def test_a_grader_local_file_beside_its_program_is_not_a_solver_output():
    """A grader reading its own tests directory names no workspace output."""
    script = b'from pathlib import Path\nprint((Path(__file__).parent / "config.json").read_text())\n'
    task = script_task(SQL_PROMPT, script)
    assert prompt_contract(task).requirements == ()


def test_a_file_the_grading_program_writes_is_environment_content():
    """A prepared program is staged by the grader, so the prompt need not ask for it."""
    script = (
        b'from pathlib import Path\nPath("/workspace/program.py").write_text("pass")\n'
        b'print(Path("/workspace/solution.sql").read_text())\n'
    )
    contract = prompt_contract(script_task(SQL_PROMPT, script))
    assert [item.value for item in contract.missing] == [SQL_PATH]


def test_a_file_written_through_a_variable_is_environment_content():
    script = (
        b'NAMED = "/workspace/program.py"\nfrom pathlib import Path\nPath(NAMED).write_text("pass")\n'
        b'print(open("/workspace/solution.sql").read())\n'
    )
    contract = prompt_contract(script_task(SQL_PROMPT, script))
    assert [item.value for item in contract.missing] == [SQL_PATH]


def test_a_workspace_command_names_the_file_it_runs():
    spec = StdioSpec(command="python3 solution.py")
    assert prompt_contract(verifyit_workspace_task("Solve the problem.", spec)).status is ContractStatus.FAIL
    named = verifyit_workspace_task("Write solution.py, then it will be run.", spec)
    assert prompt_contract(named).status is ContractStatus.PASS


def test_a_mounted_input_is_not_an_output():
    """A workspace file the task itself mounts is environment content, not a solver deliverable."""
    task = conversation_task(
        "Summarize the attached data.",
        ScriptGrader(argv=("python3", "/tests/grade.py"), placement=AgentMachine()),
        ResourceGroups(
            verifier=(inline_resource("grade.py", b'print(open("/app/data/input.csv").read())\n'),),
            worker=(inline_resource("data/input.csv", b"a,b\n1,2\n"),),
        ),
    )
    assert prompt_contract(task).requirements == ()


@pytest.mark.parametrize(
    "script",
    [
        b'import pathlib\nfor path in pathlib.Path("/workspace").glob("*.sql"):\n    print(path.read_text())\n',
        b'name = "solution"\nprint(open("/workspace/%s.sql" % name).read())\n',
        b'name = "solution"\nprint(open(f"/workspace/{name}.sql").read())\n',
    ],
)
def test_a_dynamic_path_routes_the_row_to_the_quality_review(script):
    result = prompt_contract_check(script_task(SQL_PROMPT, script))
    assert result.status is CheckStatus.UNKNOWN
    assert "dynamically" in result.detail


def test_a_grader_without_a_readable_program_is_opaque():
    task = conversation_task(
        SQL_PROMPT, ScriptGrader(argv=("sh", "/tests/missing.sh"), placement=AgentMachine()), ResourceGroups()
    )
    result = prompt_contract_check(task)
    assert result.status is CheckStatus.UNKNOWN
    assert "not a readable verifier resource" in result.detail


def test_a_relative_read_resolves_in_the_machine_workspace():
    """Without an explicit ``cwd`` a script grader reads the machine workspace, not nothing."""
    task = script_task(SQL_PROMPT, b'print(open("solution.sql").read())\n', cwd=None)
    result = prompt_contract_check(task)
    assert result.status is CheckStatus.FAIL
    assert "/workspace/solution.sql" in result.detail


def test_declared_output_paths_must_be_named():
    task = conversation_task(
        "Compute the totals.",
        ScriptGrader(argv=("python3", "/tests/grade.py"), cwd="/workspace", placement=AgentMachine(), answer_path=None),
        ResourceGroups(verifier=(inline_resource("grade.py", b"print(open('/workspace/totals.csv').read())\n"),)),
        output_paths=("/workspace/totals.csv",),
        answer_type=AnswerType.FILE,
    )
    contract = prompt_contract(task)
    assert contract.status is ContractStatus.FAIL
    assert [item.origin for item in contract.missing] == ["declared output path"]


def test_a_declared_json_schema_requires_its_required_keys():
    schema = json.dumps({"type": "object", "required": ["steps", "final_answer"]}).encode()
    task = verifyit_task("Solve the problem.", JsonSchemaSpec(), resources=(inline_resource("schema.json", schema),))
    contract = prompt_contract(task)
    assert contract.status is ContractStatus.FAIL
    assert {item.value for item in contract.missing} == {"json answer", "schema key steps", "schema key final_answer"}

    named = verifyit_task(
        'Reply as JSON with "steps" and "final_answer".',
        JsonSchemaSpec(),
        resources=(inline_resource("schema.json", schema),),
    )
    assert prompt_contract(named).status is ContractStatus.PASS


def test_a_declared_xml_element_contract_requires_its_names():
    spec = XmlElementsSpec(required=("route", "cost"))
    assert prompt_contract(verifyit_task("Plan the trip.", spec)).status is ContractStatus.FAIL
    named = verifyit_task("Wrap the plan in <route> and <cost> elements.", spec)
    assert prompt_contract(named).status is ContractStatus.PASS


def test_a_declared_csv_contract_requires_its_columns():
    spec = CsvColumnsSpec(required=("name", "score"))
    assert prompt_contract(verifyit_task("Score every entry.", spec)).status is ContractStatus.FAIL
    named = verifyit_task("Return CSV with name and score columns.", spec)
    assert prompt_contract(named).status is ContractStatus.PASS


def test_a_boxed_math_profile_requires_a_boxed_answer_marker():
    spec = MathSpec(expected="2", profile=MathProfile.BOXED)
    assert prompt_contract(verifyit_task("How many apples?", spec)).status is ContractStatus.FAIL
    named = verifyit_task("How many apples? Put the number in \\boxed{}.", spec)
    assert prompt_contract(named).status is ContractStatus.PASS


def test_a_pytest_grader_without_a_candidate_module_is_undecidable():
    spec = PytestSpec(paths=("tests/test_answer.py",))
    result = prompt_contract_check(verifyit_workspace_task("Implement the parser.", spec))
    assert result.status is CheckStatus.UNKNOWN
    assert "candidate module" in result.detail

    declared = PytestSpec(paths=("tests/test_answer.py",), candidate_modules=("solution",))
    task = verifyit_workspace_task("Implement solution.py.", declared)
    assert prompt_contract(task).status is ContractStatus.PASS


def test_a_judge_contract_reads_the_runtime_answer_not_a_workspace_file():
    task = conversation_task(
        "Explain the result in two sentences.",
        ScriptGrader(
            argv=("python3", "/tests/grade.py"),
            placement=AgentMachine(),
            judge=JudgeSpec(model="fixture/judge", references=("Two sentences.",)),
        ),
        ResourceGroups(verifier=(inline_resource("grade.py", b"print(open('/app/answer.txt').read())\n"),)),
    )
    result = prompt_contract_check(task)
    assert result.status is CheckStatus.PASS
    assert result.detail == "Named: no grader output"


def test_an_undecided_contract_routes_to_its_quality_review_criterion():
    task = script_task(SQL_PROMPT, b'print(open(f"/workspace/{name}.sql").read())\n')
    body = completion_body(task, ReviewRubric(id="fixture", version="1", criteria=()), "model", 100)
    payload = json.loads(body["messages"][1]["content"])
    assert payload["prompt_contract_undecided"]
    assert QC_CRITERION in body["messages"][0]["content"]


def test_a_failed_contract_holds_the_row_for_repair_and_never_rejects_it():
    check = prompt_contract_check(script_task(SQL_PROMPT))
    assert check_disposition(check) is Disposition.DEFER
    review = ReviewRecord(task_id="contract-probe", status=ReviewStatus.UNAVAILABLE, detail="not reviewed", verdict=None)
    decision = task_decision("contract-probe", [check], review, FilterPolicy())
    assert decision.disposition is Disposition.DEFER
    assert decision.reasons == [f"check:{PROMPT_CONTRACT_CHECK}"]


def test_a_failed_contract_is_a_neutral_exclusion_so_the_source_stays_pending():
    task = script_task(SQL_PROMPT)
    audit = TaskAudit(
        task_id=task.id,
        source=ROW,
        raw=None,
        normalized=task,
        normalization_rejection=None,
        checks=[prompt_contract_check(task)],
        review=None,
        decision=Decision(task_id=task.id, disposition=Disposition.DEFER, reasons=[f"check:{PROMPT_CONTRACT_CHECK}"]),
    )
    exclusions = {quality_exclusion(audit): 10}
    assert exclusions == {"check:prompt_contract:repair": 10}
    report = unreviewed_quality_report(
        QualitySample(10, 0, exclusions, {}, ()), SourceQualityPolicy(), coverage=QualitySampleCoverage.RAW_SAMPLE
    )
    assert report.status is not SourceQualityStatus.REJECT


def test_verify_task_reports_the_output_contract_in_the_grader_checks():
    task = script_task(SQL_PROMPT)
    checks = {check.check: check.status for check in verify_task(task)}
    assert checks[PROMPT_CONTRACT_CHECK] is CheckStatus.FAIL
    # A contract failure is not a grader failure; an unrun grader stays unverified.
    assert grader_readiness(verify_task(task)) is GraderReadiness.UNVERIFIED
