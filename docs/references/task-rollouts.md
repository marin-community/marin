# Task rollouts

`RolloutEngine.run_task(spec, model)` runs and grades one attempt of a single-stage task. It returns a
`GradedRollout`: the `Rollout`, which records what happened, and the `grade`.
The engine holds the machine factories and the harnesses; each run passes the model, the policy under rollout.
The caller owns concurrency, retries, group grading, and training projections.
The [evaluation driver](evaluation-tasks.md),
`marin.rollouts.evaluation.run_evaluation`, supplies that caller for
published evaluation corpora and writes raw FineStore attempts. Its CLI is
`experiments.evaluation.task_driver`. TaskCompendium supplies corpus metadata and
selection policy; consumers compute summaries from the raw observations.
TaskCompendium defines `TaskSpec`, its graders, and grading outcomes. Verifyit
supplies grading modes and their implementations.
Shellbox supplies machine backends. RolloutEngine supplies the harness contract, the model session that records each model turn, and the built-in harnesses.

```mermaid
flowchart TD
    Source[Source row or task package] --> Task[TaskSpec: task definition, answer format, and grader]
    Task --> Spec[TaskRolloutSpec: task, harness, machines, limits, trace]
    Config[Deployment configuration] --> Spec
    Spec --> Caller[Caller: task scheduler or rollout worker]
    Caller --> Engine[RolloutEngine: machines, grading, cleanup]
    Engine --> Harness[Harness: prompts, tools, and the loop]
    Harness --> Session[ModelSession: limits and exact tokens]
    Session --> Model[Model: public messages and exact tokens]
    Harness --> Machine[Shellbox task machine]
    Engine --> Grader[Grader: in process, through a judge service, or in a verifier machine]
    Engine --> Record[Rollout: conversations, tokens, masks, logprobs, grade]
    Record --> Caller
    Caller --> Train[Whole-rollout or step-wise training]
```

## Task and runtime specs

`TaskSpec` contains the task definition: public context, tools, output paths, answer type, answer format, grader, environment requirements, resources, source, tags, and labels.
Its `environment_requirements` includes command semantics, capability names, software, a working directory, an optional execution user, setup commands, variables, and tool-provider contracts.
A `ScriptGrader`, or a `VerifyitGrader` with a placement, names the machine it grades in with `grader.placement`.
`AgentMachine` grades in the task machine after the harness returns.
`GraderMachine` grades in a fresh verifier machine built from its own `environment`; its `collect` commands and `artifacts` carry agent state into that machine.

`TaskRolloutSpec` keeps the task definition unchanged and adds the choices that run it:

| Spec | Fields |
| --- | --- |
| `MachineRuntimeSpec` | `network`, `cpus`, `memory_mb`, `storage_mb`, `gpus`, `startup_timeout`, `cleanup_timeout` |
| `RolloutLimits` | `max_turns`, `max_total_tokens`, `model_turn_timeout`, `tool_turn_timeout`, `total_turn_timeout`, `attempt_timeout`, `verifier_timeout`, `cleanup_timeout` |
| `TaskRolloutSpec` | `task: TaskSpec`, `harness`, `task_machine`, `verifier_machine`, `limits: RolloutLimits`, `trace`, `judge_connection` |

Fields require explicit values except `trace`, which defaults to `TraceMode.EXACT_TOKENS`, and `judge_connection`,
which defaults to `None`. `judge_connection` is a verifyit `JudgeConnection` for a judge grader (see
[Grading](#grading)). It holds an API key, so `model_dump`, `model_dump_json`, and `pickle` leave it out, and a spec
loaded from them has no connection. Optional fields accept `None`. `RolloutLimits.cleanup_timeout` requires a
finite, positive value. Other deadlines accept `None` or a finite, positive value. `max_turns` and `max_total_tokens`
accept `None` or a positive integer; with `max_turns=None` an attempt ends only on its token budget, its deadlines, or
a `length` stop.

The engine receives a deployment's `ShellboxContext` and a mapping of harnesses keyed by
`TaskRolloutSpec.harness`. Register the shell harness under the name that your specs use, for
example `RolloutEngine(machines, {"shellbox": ShellHarness(command_timeout=30)})`.
Harness options, such as the shell tool's name and command timeout, belong to the registered harness:
register one harness for each configuration, and select it with `TaskRolloutSpec.harness`.
A machine selection of `None` supplies no machine.
Answer-only tasks can omit the task machine.
A `GraderMachine` grader requires a `verifier_machine` selection, except a judge, which grades on the host.
Every other grader requires `verifier_machine=None`.
An `AgentMachine` grader requires a task machine.
An attempt with a separate verifier normally leases its machine from Shellbox.
Taskforge owns the verifier machine for a round and resets it between grades.

SkyRL accepts Parquet rows with a `task_spec` JSON column. Its dataset loader turns
each canonical `TaskSpec` into a `TaskRolloutSpec` when it loads the data, using
`environment.task_sessions.task_spec` from the training configuration for limits,
harness selection and verifier machines. A task whose context ends in an assistant
message runs under the assistant-prefix harness. The `structure-closure` tasks of the
curation [task-selection artifact](task-curation.md#final-task-selection) end this way.
Other tasks use `harness_by_dataset[task.source.dataset]` when configured, or
`default_harness`, which defaults to Shellbox.
For each required machine, Shellbox tries the rollout worker's factories in deployment order.
SkyRL sets the enabled backends and their order with
`environment.task_sessions.factory_order`, which defaults to ShellSim and Docker.
Evaluation can override settings for those backends.
The launch supplies resource, network, and timeout settings under `task_machine` and
`verifier_machine`. Image verifiers take unset CPU, memory, and disk sizes from
`image_verifier_resources`. The prepared cache carries the task requirements,
runtime settings, and prompt length. Each worker supplies its deployment’s Shellbox
context. Frozen lowered rows can still load their execution user from the old
runtime field. The current worker context determines where they run.

`RolloutEngine.check(spec)` rejects a spec before any machine starts, and `run_task` calls it again. It checks the
supported requirements and the machines that engine grading needs: task resources,
and a `file` or `workspace_state` answer that the engine grades, need a task machine. It rejects a graded
`state` task, because the engine does not capture state. Then it calls the harness's own `check(task, limits)`.
Preflight and allocation use the same backend matching rules for the request's software,
`MachineCapability` bitmask, network policy, and resource sizes. Allocation also resolves
host environment variables and any package lock. Setting `execution_user` requires
`MachineCapability.CUSTOM_USER` and supplies the username separately.
A staged resource with a declared modification time requires `MachineCapability.FILE_MTIME`.
Host-backed model and judge relays require private guest loopback. Local machines
provide private loopback when their network policy denies external access.

Factories return a boolean match. Shellbox advances when a matching factory refuses startup. Once a machine starts,
task setup and grading run there. A task that requires network access declares the
`network` capability and needs a launch that permits it.

An environment with `docker_image` uses that prebuilt image. The reference must contain a SHA-256 digest.
An environment with `docker_build` keeps its inline files in the request. Docker, Daytona, and QEMU stage
the files when building the image during startup. Daytona checks the inline Dockerfile for `ADD` during
preflight. Shellbox skips factories that cannot build the requested image. Like a
registry image, a built image starts in its own `WORKDIR` unless the environment names a working directory.
`FROM` images and downloads during the build are as reproducible as the Dockerfile makes them.
An environment with `packages_lock` and no image requires a `LocalMachineFactory`.
TaskCompendium downloads the lock and the `environment.json` and `files.tar` stored beside it, if any,
then builds a managed CPython environment with the locked packages, verifyit, and the placed files.
The factory mounts the built root read-only, mounts each placed file at its declared path, sets the
declared variables and puts its Python on `PATH`; attempts share the built runtime but each gets a
fresh sandbox. The selected factory's mounts, executable paths, bubblewrap binary, and hash seed remain in use.
Building the runtime is included in the startup deadline and, for graders, the verifier deadline.
The host needs `uv`, download access for an uncached build, and a working bubblewrap setup.
Grader staging runs as root, so local grading requires a host process running as root.
Local uses delegated cgroups for CPU and memory limits when available and rejects disk
quotas and GPU allocations.

Native environments explicitly declare `CommandSemantics.LINUX_PROCESS`.
`environment.package_spec` selects Python requirements and tools through one shared
`shellbox.PackageSpec`. Bubblewrap installs Python wheels in a cached read-only environment
and uses host tools; Shellsim resolves the same declaration through its Context catalog.
`CommandSemantics.SHELL_SIMULATOR` selects built-in shell and virtual filesystem semantics,
which require `PackageSpec` and a ShellSim factory. Missing native dependencies do not imply simulation.
The default workdir is the image's workdir, or `/workspace` for the built-in filesystem.
An explicit `working_directory` overrides that selection.

Machine setup commands run as trusted root before task operations.
The task environment's `execution_user` supplies the default user for harness commands and persistent processes.
When the execution user is set, the task machine runs an execution-user probe after root setup and before model inference.
An explicit command user overrides that default. A grader in the agent's machine runs as
trusted root. A separate verifier machine uses its grader environment's execution user.

## SkyRL reply text

SkyRL reply text (`responses`, assistant content) never includes a trailing EOS or turn
terminator, even with `skip_special_tokens=False`. `response_ids` keep every sampled
token, including the terminator.

SkyRL sets `environment.task_sessions.daytona.image_build` to `snapshot` or
`declarative`. The evaluation deployment can use a separate Daytona
build mode through `evaluation_backend_options`. The override can name a different credential. Declarative builds create no persistent snapshot and
require an account that permits them.

## Harnesses

A harness is the agent loop of a task: what the model sees, which tools run, and when the attempt ends.
It implements the `Harness` protocol from `rolloutengine.harness.core`:

- `check(task, limits)` rejects a task that the harness cannot run under the limits. The engine calls it
  before any machine starts.
- `run(context, session)` runs one attempt and returns when the task is done. `HarnessContext` holds the
  task, the attempt's `RolloutLimits`, the prepared task machine or `None`, an event sink, the attempt's
  cleanup scope, and its run ID. The harness calls the model through `session`, a `ModelSession`.

A harness does not grade. After `run` returns, the engine grades the rollout with the task's grader (see
[Grading](#grading)). A harness can attach its own reward to a step with `record(data=...)`. The engine does
not read it.

### Assistant prefills

`AssistantPrefixHarness` continues the final assistant text in `ConversationInput.events` once. Register it
and select it explicitly with `TaskRolloutSpec.harness`:

```python
from rolloutengine.harness.assistant_prefix import AssistantPrefixHarness

engine = RolloutEngine({}, {"assistant_prefix": AssistantPrefixHarness()})
spec = TaskRolloutSpec(
    task=task, harness="assistant_prefix", limits=limits, task_machine=None, verifier_machine=None
)
```

The task must use a plain-text conversation answer. The harness keeps the assistant prefix last and
sets `extra_body.continue_final_message=True` and `extra_body.add_generation_prompt=False`. The transport
must support these rendering options. Ordinary chat rendering does not infer continuation from the last
message's role.

Final tool schemas can condition the continuation. Interactive tools, tool providers and agent
capabilities are rejected during preflight. The grader can have its own verifier environment and private
resources. The model must return the continuation as assistant text: parsed reasoning or tool-call
channels make the attempt invalid, so parser behavior cannot silently turn a continuation into a normal
zero reward. When the last token of a continuation is the tokenizer's EOS, `<|eot_id|>` or `<|im_end|>`,
SkyRL's model client cuts that token from this text, except after a `length` stop. Response token IDs keep it.
Structural-closure grading concatenates its fixed text prefix with this continuation and scores the first
completed outer structure.

The selected model tokenizes the conversation and prefill. Training records its actual prompt and sampled
response tokens with their logprobs through the normal model session. Historical token IDs do not constrain
the task. Backends can use `TraceMode.MESSAGES` when only text and usage are available.

### Model session

A harness calls the model through its `ModelSession`, which records the exact tokens and applies the turn
and token limits:

- `start(prompt)` starts a new conversation with a `Prompt`: public messages, model options, and optionally
  exact prompt `token_ids`. It returns the model's turn. A later `start` starts another conversation, for
  example after the harness makes its history shorter or changes its tools. The rollout keeps each
  conversation as a `ConversationRecord`, and the task machine does not reset.
- `reply(observations, *, token_ids=None, options=None)` sends new messages after the model's last message
  and returns the next turn. `token_ids` pins the exact tokens of the next prompt. `options` can update output caps.
- `record(*, observations=(), data=None, metrics=None)` adds to the step of the last turn, between model
  requests: final observations that the model never receives, the harness's data, and metrics. A turn with
  recorded observations takes no `reply`.

Harnesses declare `context_recovery`: `NEVER` stops or fails the attempt using the original error, `ALWAYS`
permits recovery, and `AFTER_TURN` permits it after a completed model turn anywhere in the attempt.
Model adapters report context refusals by raising `ContextRejected(original_error, message)`; when recovery
is permitted, the session raises `ContextWindowExceeded` without recording the refused request, spending a
model turn or resetting cumulative limits or attempt deadlines. The shared `AgentHarness` uses `ALWAYS`.

The session applies these rules:

- One request can be open at a time. A second one raises `RuntimeError`.
- The record holds the assistant message that the model returns. A harness can parse it, but must not change it.
- A request changes the record only when the model answers or fails. A request that is cancelled while the
  model generates changes nothing, so the harness can send it again. If the attempt ends first, the record
  keeps the request without an answer, unless the harness records final observations after it.
- After a limit ends the attempt, the next `start` or `reply` raises `LimitReached` with the stop reason. A
  failed model request, or a turn that breaks the token contract, raises `RolloutEnded` with the error as its
  cause. The harness lets both propagate. For a token-contract violation, the engine then raises
  `RolloutContractError`. A harness that catches a refusal and asks again gets the same refusal, until a turn
  or attempt deadline stops it. After the attempt deadline, each request raises `CancelledError`, also in a
  harness that caught the first cancellation. After a refusal, `record(data=..., metrics=...)` still adds to the
  step of the last turn until the record is final, for example to attach a final reward. If no turn exists,
  `record` raises the refusal again, so the refusal stays the outcome of the attempt.
- The record is final when `run` returns or raises, or when a turn or attempt deadline expires. The session
  then cancels a model call that is still open, for example in an agent's HTTP handler, and ignores its result.
  Thus the grader and the returned rollout see the same record.

### Cleanup

`HarnessContext.cleanup.push(name, close)` registers a coroutine function that closes a resource of the
harness, for example a tool session or the agent itself. These closes run in reverse order when the harness
ends, before output capture and grading, as Harbor cancels its agent before it verifies.
`HarnessContext.cleanup.push_after_grading(name, close)` registers a close that runs after grading, before the
machines close, for state that the grader may check: Terminus ends its tmux session there, because ending it
kills the services the agent started in its terminal. Each close has `RolloutLimits.cleanup_timeout`. A failure
becomes a cleanup error and does not change the record or the grade.

### Run a harness alone

`harness_rollout(harness, task, model, *, limits, machine=None, trace=TraceMode.EXACT_TOKENS, events=NO_EVENTS,
rollout_id=None)` from `rolloutengine.recorder` runs one harness on one task with one model, without the engine. It
starts no machine and does not grade. The turn limits and `total_turn_timeout` apply. The harness's closes run
at the end, the closes registered with `push` first, and `Rollout.metrics["cleanup_error_count"]` counts the closes that failed. An attempt that fails
raises `RolloutInterrupted` with the rollout so far.

Use `prepare_machine` to start a machine with the task's resources and setup commands. The machine closes
when the context exits.

```python
from rolloutengine.machines import prepare_machine

async with prepare_machine(
    task.environment_requirements, task.resources.all + task.resources.worker, machines, runtime, cleanup_timeout=30
) as machine:
    rollout = await harness_rollout(ShellHarness(command_timeout=30), task, model, machine=machine, limits=limits)
```

### Step harness

`StepHarness(open_episode)` from `rolloutengine.harness.step` runs an `Episode`, a step-style loop, and accepts every
task. `open_episode(context)` starts one episode for each attempt. An episode class whose constructor takes the
context can be `open_episode`:

1. `prepare()` returns the first `Prompt`. The harness calls `start` with it.
2. `advance(turn)` runs the turn's operations and returns a `Transition`. If the transition is not done, the
   harness calls `reply` with its observations and token IDs.
3. `close()` releases the episode's resources in the attempt's cleanup.

A `Transition` has these fields:

- `done` ends the attempt after this turn. The observations of a done transition are recorded but not sent.
- `observations` are the new messages of the next request, and `token_ids` can pin its exact prompt tokens.
- `metrics` holds the step's metrics. `Rollout.metrics` starts from the last step's metrics.
- `data` is the harness's own record of the step, for example the rewards that a trainer reads. The engine
  keeps it in `RolloutStep.transition` and does not read it. Per-token values must have one entry for each
  token in `step.turn.response_token_ids`. `RolloutStep.response_end` is the index of the turn's last response
  token in the conversation's `response_token_ids`.

### Agent harness

`AgentHarness(agent)` from `rolloutengine.harness.external` runs an agent that owns its prompts and tool loop,
for example an installed agent behind an HTTP proxy. `agent(context, complete)` sends one `Prompt` at a time to
`complete` and receives the exact `ModelTurn`:

```python
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.external import AgentHarness
from rolloutengine.models import Prompt


async def run_agent(context, complete):
    turn = await complete(Prompt(({"role": "user", "content": "Fix the failing test."},), {}))
    ...

engine = RolloutEngine(machine_factories, {"agent": AgentHarness(run_agent)})
```

`complete` obeys these rules:

- A prompt that extends the last prompt with the model's message, under the same options, is a `reply`. Its
  `token_ids`, if any, pin the next request. After a turn that finishes within its token limit, a prompt
  without pinned tokens can also reply with equivalent messages and updated output caps (`max_tokens`,
  `max_completion_tokens`, or `max_output_tokens`). Message comparison accepts empty optional text fields
  and reserialized tool argument JSON.
  Other prompts start a new conversation.
- The agent can call `complete` from other tasks, such as HTTP handlers. One model request can be open at a
  time: a call that needs the model while another call waits for it raises `RuntimeError`.
- The session does not reply to a turn cut by its output limit. `AgentHarness(agent, length_stop=...)` decides what
  a prompt that extends such a turn does: `LengthStopPolicy.END`, the default, ends the attempt with stop reason
  `length`; `LengthStopPolicy.NEW_CONVERSATION` starts a new conversation with the prompt's full history.
- The last prompt again, for example after the HTTP client lost the response, gets the same turn without a new
  generation. A call that is cancelled while the model generates loses that generation, and a retry generates
  again.
- When the attempt ends, each call waits until the cleanup, which runs before grading. The cleanup cancels the
  agent, so that it sends no further commands while the task machine is graded. Processes it left running on
  the machine keep running until the machines close. Waiting calls in tasks that the agent does not await,
  such as HTTP handlers, then raise `RolloutEnded`.
- When it is cancelled, the agent must release its own subprocesses and network resources and stop within
  `cleanup_timeout`. An agent that does not stop in that time is a cleanup error, and the machines close.
- An agent that fails while the attempt runs ends only its own attempt: `run_task` raises
  `GradedRolloutInterrupted` with the record so far. A failure after the attempt ends, for example during
  grading, is a cleanup error.
- `check` rejects a task that declares tools other than a shell binding: final tools, the
  `submit_answer` tool of an `AnswerCall` task, other interaction tools, and tool providers. The agent harness
  does not give these tools to the agent. An agent that serves them needs its own harness, whose `run` can call this harness's `run`.

### Terminus-2

`terminus_harness(options)` from `rolloutengine.agents.terminus.agent` returns an `AgentHarness` that runs
Harbor's Terminus-2 agent on the task machine. The task context must be one user instruction. The agent keeps
Harbor's prompts, JSON and XML response formats, tmux keystroke handling, 10,000-byte terminal output limit,
completion confirmation, and summarization near the context limit or after a context rejection. Its requests go
through `complete`, so the rollout records each one, including the summarization requests; all of them count
toward `RolloutLimits.max_turns`. Set `TerminusOptions.max_main_turns` to cap terminal interaction turns
independently of summary requests. After a reply cut by its output limit, the agent asks again in a new conversation.

```python
from rolloutengine.agents.terminus.agent import TerminusOptions, TerminusParser, terminus_harness

options = TerminusOptions(
    parser=TerminusParser.JSON, max_input_tokens=32768, max_output_tokens=8192, served_max_model_len=32768
)
engine = RolloutEngine(machine_factories, {"terminus-2": terminus_harness(options)})
```

`TerminusOptions` holds Harbor's settings: `max_input_tokens` and `max_output_tokens` are Harbor's `model_info`
limits, and each main request asks for `max_output_tokens`. The context limit is `max_input_tokens`, or the
served `max_model_len` less 8 tokens when that is smaller. Harbor counts prompt tokens with the server's
`/tokenize` route; the lifted agent counts the chat through its last answered prompt with the prompt tokens that
the model reported, and estimates the messages after it at three characters per token. An explicit
`setup_timeout` bounds tmux startup and starts the agent turn deadline when tmux is ready. The offline
evaluator records messages. SkyRL runs the same harness through its exact-token model callable.

### Pi

`pi_harness(options, tokenize)` from `rolloutengine.agents.pi.agent` runs Harbor's installed Pi agent in the task
machine. The task image provides Pi, Node.js and `python3`; with `PiOptions.version` set, setup fails unless the
image's `pi --version` matches. The task context must be one user instruction, which can start with a dash.
The agent uses Harbor's provider and compaction configuration, context-budget extension, and endpoint staging.
The harness sets Pi's `httpIdleTimeoutMs` to zero so that the rollout's model-turn deadline governs slow requests.
Pi's output goes to `/logs/agent/pi.txt` in the task machine.

Pi calls the model through a relay at `http://127.0.0.1:8788/v1` inside the task machine. Shellbox's HTTP service
carries each request over the machine's process pipes to the host, where the relay answers it with the harness's
`complete`. Daytona, Docker and local machines therefore need no network route to the evaluation worker, and
the policy model's credentials stay on the host; Pi sends the key `EMPTY`. The rollout records
each chat request, including Pi's compaction requests. A streaming request gets the whole answer as one buffered
event stream. Before each request, Pi's context-budget extension counts the prompt with the relay's `/tokenize`
route, which calls `tokenize` on the host. `VllmTokenizer` tokenizes with the vLLM server behind a `ChatModel`
client:

```python
from rolloutengine.agents.model_relay import VllmTokenizer
from rolloutengine.agents.pi.agent import PiOptions, PiThinkingFormat, pi_harness

options = PiOptions(
    model="served-model",
    thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
    max_input_tokens=32768,
    max_output_tokens=16384,
    version="0.87.0",
)
engine = RolloutEngine(machine_factories, {"pi": pi_harness(options, VllmTokenizer(client, "served-model"))})
```

The relay moves request fields that are not OpenAI chat parameters, such as `chat_template_kwargs`, into
`extra_body`. Serve it with `ChatModel` under `TraceMode.MESSAGES`, so that context-length rejections reach Pi as
`context_length_exceeded` errors. Context-length exits and ordinary errors after a completed turn end the agent
normally so the engine can grade its work. An ordinary error before the first completed turn fails the attempt with
Pi's diagnostic. If Pi reports a transport failure, the evaluation can retry the attempt. Signal kills and
authentication errors fail the attempt. When the relay answered a `/tokenize` request with a 502 response because
`tokenize` failed, Pi's error exit fails the attempt with the tokenizer's error, which an evaluation retries.
The harness accepts the task's `mcp:v1` tool providers, the MCP servers that Harbor's
importer lowers from `task.toml`, and configures Pi's MCP extension for them.

### mini-swe-agent

`mini_swe_harness(options, tokenize)` from `rolloutengine.agents.mini_swe.agent` returns an `AgentHarness` that
runs mini-swe-agent 2.1.0 as Harbor configures it: `DefaultAgent` with mini-swe-agent's `mini.yaml`, native tool
calls with one `bash` tool, and no cost or step limit. The task context must be one user instruction. The loop runs
on the host; the task machine runs the commands. The agent keeps mini-swe-agent's prompts, its observation template,
which keeps the first and last 5,000 characters of a long output, and its format-error prompt, which answers a
reply without a valid `bash` call; that reply leaves the history. Each command runs in a fresh `/bin/sh` subshell
with stderr in stdout, a 30-second timeout and `mini.yaml`'s environment, such as `PAGER=cat`. A command whose first
output line is `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`, with exit status 0, ends the agent, and the engine grades
the task machine.

```python
from rolloutengine.agents.mini_swe.agent import MiniSweModelFormat, MiniSweOptions, mini_swe_harness
from rolloutengine.agents.model_relay import VllmTokenizer

options = MiniSweOptions(max_input_tokens=32768, max_output_tokens=8192, model_format=MiniSweModelFormat.OPENAI)
engine = RolloutEngine(
    machine_factories, {"mini-swe-agent": mini_swe_harness(options, VllmTokenizer(client, "served-model"))}
)
```

Before each request, the agent counts the prompt with `tokenize`, the server's `/tokenize` route, as Harbor's
context-limited model does, and asks for at most `max_output_tokens` and the context left: the smaller of
`max_input_tokens` and the served `max_model_len`, less the prompt. When no reply fits, or the server rejects the
request as too long, the agent ends normally and the engine grades the attempt. The history keeps each reply as the
server sent it, including its `reasoning`; `MiniSweModelFormat.K2_HORIZON` also gives every assistant message a
`reasoning` field, empty when the reply had none, as K2-Horizon's chat template requires. Serve it with `ChatModel`
under `TraceMode.MESSAGES`. The port departs from Harbor where mini-swe-agent would crash on a reply: a `bash` call
whose arguments are not an object, or whose `command` is not a string, gets the format-error prompt. Commands run
with the machine's default environment and working directory, without the variables of Harbor's installed agent.

### Shell harness

`ShellHarness(*, command_timeout, output_limit_bytes=DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES, shell_tool=ShellToolConfig(),
tools={})` from `rolloutengine.harness.shell` serves a shell tool on the task machine and host tools from tool providers,
and ends on a final response.
`command_timeout` must be `None` or positive and finite.
`output_limit_bytes` is the most bytes of stdout, and of stderr, that one shell-tool command returns to the model. It
must be positive, and its default is the machine output limit, 1 MiB.
The shell harness exposes `shell(command: string)` when the task declares the shell capability.
Each command runs through `bash -c`. Files persist between commands; shell variables do not.
TaskSpec can own the shell interface when its prompt names a particular tool. Declare the
function in `interaction_tools` and bind it explicitly:

```python
interaction_tools=(FunctionDefinition(
    name="Bash",
    parameters={"type": "object", "properties": {"script": {"type": "string"}},
                "required": ["script"], "additionalProperties": False},
),),
tool_bindings={"Bash": ShellToolBinding(command_parameter="script")},
```

The shell harness preserves that definition and prompt. It supports one shell binding
with one required, unconstrained string argument; unsupported schemas fail before machine
acquisition. Tool names alone never select an executor. Other interaction tools and
provider contracts require a registered tool provider or another harness.

### Tool providers

A tool provider serves host tools for one action interface. Register providers with the shell harness,
`ShellHarness(command_timeout=30, tools={"checker:v1": provider})`; the key matches
`ProviderRequirement.action_interface` in `environment_requirements.tool_providers`.
No provider is registered by default.

```python
from rolloutengine.harness.shell import ToolCallResult, ToolContext


class Checker:
    def tools(self, requirement):
        return (CHECK,)  # FunctionDefinitions advertised to the model

    async def open(self, context: ToolContext) -> "CheckSession":
        return CheckSession(context.machine, dict(context.requirement.initial_state))


class CheckSession:
    def __init__(self, machine, state):
        self.machine, self.state = machine, state

    async def call(self, name, arguments) -> ToolCallResult:
        result = await self.machine.run(Command(("cat", arguments["path"])))
        return ToolCallResult(result.stdout.decode(), done=True)

    async def close(self) -> None:
        pass
```

The shell harness advertises each provider's tools after the shell tool and runs a turn's calls in order.
It serves the shell tool itself as a `ToolProviderSession` that runs commands on the task machine, so every tool
call goes through the same interface: the harness looks up the call's name among the shell and provider tools.
A call that names no advertised tool returns the observation `{"error": "Unknown tool: <name>"}`.
When the harness starts, it opens one `ToolProviderSession` per requirement with a `ToolContext`: the task machine,
or `None` for a task without one, and the task's `ProviderRequirement`, including its `initial_state`.
Attempts never share a provider session, so provider state cannot leak between rollouts; each session closes
in the attempt's cleanup. `ToolCallResult.content` becomes the tool observation verbatim; it is text, as in a chat tool message, and providers usually encode JSON in it.
`done=True` ends the rollout after the current call, like a final tool; grading follows.
Non-object arguments return the JSON error observation that shell calls use; the provider validates the rest.
A provider-only task needs no task machine.

The shell harness's check rejects these tasks before machine acquisition:

- a provider requirement whose action interface has no registered provider;
- a provider tool whose name matches the shell tool, a final tool, the answer tool, or another provider tool;
- an interaction tool that neither the shell binding nor a provider serves, or that differs from the provider's definition.

A task can declare a provider's tool in `interaction_tools` to fix its definition; the shell harness advertises it once.

For tasks that declare only the shell capability, the harness supplies the interface.
Pass `shell_tool=ShellToolConfig(name="terminal", command_parameter="cmd")` to `ShellHarness`
to advertise `terminal(cmd)`. Import `ShellToolConfig` from `taskcompendium.runtime.shell`;
An explicit task binding takes precedence.
Collisions with final-answer tools are rejected before machine acquisition.

```mermaid
flowchart LR
    Task[Task prompt + tool definition + explicit binding] --> Resolve[Resolve tool interface]
    Harness[Harness fallback for shell capability] --> Resolve
    Resolve --> Tools[Advertised definition]
    Tools --> Model
    Model --> Call[Named tool call]
    Call --> Execute[Shared decoder and Bash executor]
    Resolve --> Execute
    Execute --> Machine[Shellbox agent machine]
    Machine --> Observation[Tool observation]
    Observation --> Model
    Machine --> Submission[Output capture]
    Submission --> Grader[TaskSpec grader]
```

RolloutEngine and curation share call decoding, execution, and JSON observations: stdout,
stderr, exit code, reason, and separate stdout/stderr truncation flags. Each stream holds at most
the machine output limit, 1 MiB in RolloutEngine, or the lower `ShellHarness.output_limit_bytes`; output past it is
lost, and its truncation flag is set.
The engine does not keep the rest: a model that expects long output redirects it to a file in the
workspace and reads it with later commands. A harness that runs an agent for its results can set a lower
`output_limit_bytes` as a safety net, so that one large output cannot fill the agent's context. The harness
advertises the tools its environment supplies. Trajectories retain the chosen names and call
IDs. Graders consume the resulting submission independently of the tool interface.

The model receives only public context, answer-format instructions, tool definitions, and task observations.
The serialized task and `TaskRolloutSpec` contain the grader and verifier resources. Do not send them to the model.
Oracle resources contain control inputs for task-curation checks. They do not enter a rollout.

## Run outputs

After the harness ends and before grading, the engine captures the regular files under `TaskSpec.output_paths`
from the task machine once, for every grader kind.
`Rollout.outputs` maps each absolute file path to its bytes. Files outside `output_paths` are not returned.
A task without a task machine or without output paths returns an empty mapping.
Capture uses the budgets of `taskcompendium.runtime.output_capture`: at most 1,024 files and 16 MiB in total.
The task's grader grades this capture without downloading the files again.

Capture runs inside the verifier deadline, as part of the final grading phase.
A capture failure or expired deadline raises `RolloutInterrupted` with operation `grade`.
A record interrupted before capture, during startup, during the harness, or at an attempt deadline that expires before capture completes, has empty `outputs`.
A record interrupted after capture, by a grading failure, a model failure, or an attempt deadline that expires during grading, retains `outputs`.
An attempt can end before the first model response without failing: at a limit, or when an `AgentHarness` agent
returns after the model rejected a request for its context. The engine grades the work such an attempt left on
the machine, with an empty assistant reply as the conversation. A task whose answer is the conversation gets an
unavailable grade instead, and its record has empty `outputs`.

## Grader files

When the grader has a `GraderMachine` placement, and it is not a judge, the engine stages grading inputs on the verifier machine after the harness ends.
The verifier machine receives verifier resources under `/tests`, `resources.all`, `resources.worker`, captured `output_paths`, and the extracted answer.
The placement's collect commands run as root on the task machine, then its artifacts are copied from the task machine.
Collect commands and artifacts require a task machine.

When the grader has an `AgentMachine` placement, the engine grades in the task machine after the harness returns,
as Harbor's shared verifier does. As root, it empties `/logs/verifier` and installs the verifier resources under
`/tests`, the verifyit specification, the conversation and the extracted answer. The grader then runs with the task
machine's default user and network policy, and reads every file and change the agent left, not only `output_paths`.
Resources the harness pushed for cleanup, such as tool sessions and the agent itself, close before grading;
those pushed with `push_after_grading`, such as the agent's terminal, close after it.
Artifacts specify a source, target, kind, exclusions, and missing-file policy.
Directory exclusions use `tar --exclude` on the task machine.
Artifact inspection and archive creation use the task machine's default command user.
RolloutEngine configures this as the agent's execution user.
Artifact collection requires `sh`, `tar`, and a writable `/tmp` on the task machine.
Source inspection rejects symlinks in the source path and its ancestors.
Archive extraction rejects included symlink and hardlink members.
A root-owned temporary directory that the non-root agent cannot modify prevents archive-path replacement.
Source inspection does not provide an atomic filesystem snapshot.
Expanded contents have a 1 GiB limit, with at most 100,000 members.
These checks run after download and do not limit transfer buffers or downloaded bytes.
Invalid artifacts and missing required artifacts give `SUBMISSION_FAILURE` with reward zero.
Archive command failures, archive timeouts, and provider or host I/O failures remain infrastructure errors.

## Rollout events

`RolloutEngine(machine_factories, harnesses, observer=observer)` reports progress while an attempt runs.
The observer implements `async def on_event(self, event: RolloutEvent) -> None`.
A `RolloutEvent` carries the attempt's `rollout_id`, the task's `task_id`, its `index`, its `emitted_at`, and a
`payload`. `index` is the event's position in the attempt, counted when the engine emits it, so a missing index
is an event that the observer did not receive. The last events of an attempt can be lost without a gap, so the
events are complete when `AttemptEnded` is among them and every lower index is present. `emitted_at` is the
wall-clock time of the emit in seconds since the epoch, because delivery is later.
`run_task(spec, model, rollout_id=...)` sets the rollout ID. Without one, each attempt gets a new random ID, so the events
of repeated attempts of a task stay apart. `(rollout_id, index)` identifies an event and `index` starts at 0 in each
attempt, so a caller that sets the rollout ID must give each `run_task` call a new one, also when it retries the same
task. `Rollout.rollout_id` returns the ID, so a caller can match a rollout with its events.
Each payload is a frozen dataclass from `rolloutengine.models` whose `type` field is a `RolloutEventType`, so a payload serialized with `dataclasses.asdict` keeps its type.
Durations are wall-clock seconds.

| Payload | Emitted | Fields |
| --- | --- | --- |
| `AttemptStarted` | After validation, before machine acquisition | `harness`; `trace`, which tells whether the attempt's token counts are checked; and the `dataset` of the task's source |
| `MachineReady` | After task-machine setup; not emitted without a task machine | `duration` |
| `ConversationStarted` | When the session records the first request of a conversation: the model answered or failed, or the harness ended | the request's `messages` and `options`; `duration` from the start of the harness, or from the last model turn, to the request |
| `ModelTurnCompleted` | After a model turn passes the token checks | `turn_index`, assistant `message`, `stop_reason`, prompt and response token counts (as reported and unchecked under `TraceMode.MESSAGES`), `usage`, `ModelTurn.metadata`, `duration` |
| `ToolCallCompleted` | By a harness, per tool call that returns an observation | `call_id`, `name`, `observation_bytes`, `done`, `duration` |
| `TransitionCompleted` | When the session records what followed a turn: the harness's next request, a refusal at a limit, or the end of the harness | `turn_index`, `done`, `observations`; `duration` from the turn to the next request or the end |
| `Graded` | After grading returns | `status`, `reward`, `error`, `failure`, `duration` of output capture and grading |
| `AttemptEnded` | After cleanup, when `run_task()` returns or raises `RolloutInterrupted` | `stop_reason`, or the interrupted `operation` and its `error`; `duration` of the whole attempt; `turns` and `total_tokens` |

The engine's events carry the conversations: `ConversationStarted` the first request of each conversation,
then for each turn `ModelTurnCompleted` the assistant message and `TransitionCompleted` the observations, so an
observer can follow the transcript for any harness. The events agree with the record: a request that is
cancelled and sent again gives one event. `ToolCallCompleted` carries per-call timing and outcome. Its
observation is the `TransitionCompleted` message with the same `tool_call_id`. Event fields are the record's
own messages, so an observer must not change them.

Harnesses emit their own payloads through `HarnessContext.events`, an `EventSink` whose `emit` never blocks.
The shell harness emits `ToolCallCompleted`.
Delivery is in order and never blocks the attempt. When 1,024 events of an attempt wait for delivery, the attempt drops new events.
After the machines close, the engine delivers the remaining events within `cleanup_timeout`.
An observer exception is logged and ends delivery for that attempt.
Neither a slow nor a failing observer changes the rollout's record, grade, or deadlines.
`Rollout.metrics` counts events the observer did not receive: `observer_dropped_events`, `observer_undelivered_events` and `observer_error_count` appear only when nonzero.
Events still queued when the process dies are lost.
Concurrent attempts deliver to a shared observer concurrently.
No end event is emitted when a token-contract error or cancellation propagates.

### Finelog observer

`rolloutengine.finelog_observer.FinelogObserver` writes each event to two Finelog tables. It needs the
`marin-finelog` package, and the caller owns the `LogClient`.

```python
log = FinelogRolloutLog(client)
engine = RolloutEngine(machine_factories, harnesses)
scope = RolloutScope(
    run_id=run_id,
    run_attempt_id=run_attempt_id,
    phase="train",
    policy_step=policy_step,
    group_id=group_id,
    repetition_index=repetition_index,
    retry_index=retry_index,
)
observer = FinelogObserver(log, scope, content_fraction=1.0)
await engine.run_task(spec, model, rollout_id=unique_rollout_id, observer=observer)
await asyncio.to_thread(log.flush, 60)
```

| Table | One row for each | Content |
| --- | --- | --- |
| `rolloutengine.events` | Event | The scope, the scalar fields of the payload, and the size of the event's content |
| `rolloutengine.messages` | Message | The message as JSON in `content`, and one `options` row for each conversation |

Every row has the scope: `run_id` and `run_attempt_id` are the `run_id` and `attempt_id` of
`marin.rollout_runs`, which has the producer, the model, and the job of a run. `phase` is the part of the run,
such as training or evaluation, and `policy_step` is the step of the weights that the task attempt sampled from.
`group_id` names the rollout group, the repetitions of one task that the loop dispatched together;
`repetition_index` numbers the attempt's repetition in that group, and `retry_index` counts the earlier attempts
of the same repetition, from 0. `rollout_id` is the `rollout_id` of `run_task`, so give each task attempt a
unique one.

In the events table, payloads share the columns `duration`, `stop_reason`, `done`, and `error`, so the meaning
of those follows `event_type`. Other columns name their payload: `tool_call_id` and `tool_name` are the `call_id`
and `name` of `ToolCallCompleted`, `grade_status` and `grade_failure` the `status` and `failure` of `Graded`,
`failed_operation` the `operation` of `AttemptEnded`, and `trace_mode` the `trace` of `AttemptStarted`.

To read a transcript, order the message rows of one `rollout_id` by `event_index`, then `message_index`.
`ConversationStarted` writes every message of the first request, `ModelTurnCompleted` the new assistant message,
and `TransitionCompleted` the new observations. A harness that starts a new conversation writes its messages
again.

`content_fraction` is the share of task attempts whose content is written. A hash of `rollout_id` decides, so a
task attempt has all of its content or none, and the events table has every task attempt. On an event row,
`content_chars` is the size of the content also when it is not written, `content_captured` says that it was
written, and `content_rows` how many rows, so a captured event with fewer message rows lost some. A message
longer than 1 MiB is cut and marked `truncated`.

The messages table repeats content that other stores hold after the fact. The FineStore archive of an evaluation
has the transcript of each finished attempt, and SkyRL trajectory retention keeps a sample of the trajectories of
an RL run. This table has the turns of a task attempt while it runs, for every producer, in one place that SQL
reads across runs. Finelog is telemetry here, and the returned `Rollout` stays the record: a retry can repeat a
row, so remove duplicates on `(rollout_id, event_index, message_index)`, and rows are lost when the engine's
event queue or a table's buffer is full, or when the process dies.

Each table buffers its rows in the process, up to 200,000 rows and 64 MiB of events or 128 MiB of messages by
the client's size estimate. While Finelog is slow or down, a process with both buffers full held 132 MiB of event
rows and 160 MiB of message rows, and then lost the oldest rows. `FinelogRolloutLog.flush` waits for the buffered
rows and logs a table whose rows Finelog did not confirm, because they were lost or the wait timed out. It blocks,
so call it off the event loop, and call it before the client closes.

## Deadlines and failures

| Field | Boundary |
| --- | --- |
| Machine `startup_timeout` | Machine creation, resource upload, setup commands, and the explicit execution-user probe |
| `model_turn_timeout` | One model request |
| `ShellHarness(command_timeout=...)` | Each shell-tool command, including separate calls within one model turn |
| `tool_turn_timeout` | The time from a model turn to the harness's next request or its end, including its tool operations; a cancelled request starts it again |
| `total_turn_timeout` | The time from the first model request or the end of explicit agent setup, across all turns in one attempt |
| `attempt_timeout` | Task startup, the harness, and final verification |
| `verifier_timeout` | Output capture and the full `grade` call, including separate verifier startup and artifact transfer |
| `RolloutLimits.cleanup_timeout` | Each cleanup action, outside the attempt deadline |
| Machine `cleanup_timeout` | Optional override for that machine's cleanup action |

The total-turn deadline excludes task startup and final verification. Pi and Terminus-2 start it as soon as they finish setup when setup has its own timeout.
Its expiration cancels the harness and starts grading with `stop_reason="total_turn_timeout"`.
A conversation grader receives no submission when the model never replies. A workspace grader can still score work left on the machine.
Backend command limits also stop commands that outlive an enclosing coroutine deadline.
The command limit is separate from the tool-turn deadline.
When these limits are finite, the shell harness's check requires the command limit to be less than the tool-turn deadline.
Configure the tool-turn deadline to allow the commands and backend cleanup within that turn.
A timed-out shell command returns a `timed_out` tool observation. The model can continue the task.
Expiration of the tool-turn deadline interrupts the harness with operation `advance`.

`max_total_tokens` sets a threshold for stopping model requests in one attempt.
Each request charges its prompt tokens plus its response tokens. The prompt includes the served prefix of
earlier turns, so a request charges the full prefix again; a new conversation does not clear the total.
If the model callable sets `ModelTurn.usage` (`TokenUsage(prompt_tokens, completion_tokens)`), the engine
charges those counts. Otherwise it charges `len(prompt_token_ids) + len(response_token_ids)`.
Without a new conversation, the next prompt holds at least the previous request's prompt and response.
After each response, the session refuses the next request when the tokens spent plus that request's count reach
`max_total_tokens`. The new observations of the next request are not in that count, so the last request sent
can exceed the budget by its observation and response tokens.
The harness handles the last response; its next request raises `LimitReached`, and the engine grades with
`stop_reason="budget_reached"`. The budget takes precedence when that request also uses the last permitted turn.
With a budget set, a turn that reports neither `usage` nor prompt token IDs, which `TraceMode.MESSAGES` allows,
raises `RolloutContractError` rather than charging nothing.
Final grading receives the conversation through the last response, without its observations.

`RolloutInterrupted` retains the failed operation, served token evidence, and original exception cause.
Its `rollout` field contains the retained record. Its `operation` field identifies the failed operation:
`prepare` when the harness failed or returned before its first model turn, and `advance` after one. A limit, or a
context rejection that the agent handles by returning, ends the attempt before its first turn without a failure. `harness_rollout` raises
`RolloutInterrupted`. `run_task` raises its subclass `GradedRolloutInterrupted`, whose `grade` field contains the
grade of the completed turns, or an unavailable grade when the attempt stopped before grading.
Startup failures retain an empty record.
A model failure after a completed turn triggers grading of the completed state.
If that grading fails, the operation stays `model`, and a note on the model error names the grading failure.
A turn that the harness did not finish handling retains a terminal step with `metrics["advance_incomplete"] = 1.0`
(`ADVANCE_INCOMPLETE`). Training callers must exclude that step from their training projections.
`RolloutInterrupted.rollout.failure` names the exception type. Its `diagnostics` hold the `operation`, the first
2,000 characters of the message as `error`, and the `notes`. Pickle keeps the `rollout`, `operation`, and `grade`.
Token-contract failures propagate as `RolloutContractError`.
External cancellation remains cancellation. An `AgentHarness` agent that ends with a `CancelledError` before the
engine stops it fails its attempt.

Cleanup errors preserve a completed grade or the original execution failure.
`grade.diagnostics.cleanup_errors` contains cleanup operation names and exception types.
`metrics.cleanup_error_count` contains their count.
At its deadline, the engine cancels a cleanup action and records a cleanup error.
An action that does not stop at once ends in the background.
A machine whose creation finishes after the attempt ended is closed in the background.
A failure of this background work appears only in the log.

## Grading

Grading receives the stop reason, including turn and token-limit endings.
The engine carries that reason in `GradingAttempt.stop_reason`; sandboxed graders
can read `TASKCOMPENDIUM_STOP_REASON`. The reason is context, not a prerequisite for grading.
A reasoning-only final response becomes an empty answer in grading evidence; the raw provider
response remains in the rollout. Existing file submissions are still captured and graded.

The engine grades by grader kind:

| Grader | Grading |
| --- | --- |
| `VerifyitGrader` without a placement | `taskcompendium.grading.grade_answer` on the host, in a worker thread |
| `VerifyitGrader` with a `GraderMachine` placement | `taskcompendium.runtime.grading.grade_in_sandbox` runs the verifyit command on the verifier machine |
| `VerifyitGrader` with a judge mode (`JudgeSpec`) | `taskcompendium.grading.grade_remote_judge_answer` on the host, in a worker thread, through the judge service |
| `ScriptGrader` with a `GraderMachine` placement | `grade_in_sandbox` runs the grader command on the verifier machine |
| `ScriptGrader` or `VerifyitGrader` with an `AgentMachine` placement | `taskcompendium.runtime.grading.grade_in_agent_machine` runs the grader on the task machine |
| `NoGrader` | `GradeResult(Outcome.UNAVAILABLE, None, reason)` |

A judge grades on the host even when its grader declares a placement, so it uses no verifier machine. It calls
the service of `TaskRolloutSpec.judge_connection`, or else of `VERIFYIT_JUDGE_BASE_URL` with the key in
`VERIFYIT_JUDGE_API_KEY`. The judge model is `JudgeSpec.model`, or else `VERIFYIT_JUDGE_MODEL`. The judge reads the
conversation's answer, or for a `file` answer the captured file's text. Each judge request has `JudgeSpec.request_timeout`, 120 s by default, and for every rubric except
labels the OpenAI client retries a failed request up to two times. The verifier deadline stops only the engine's
wait: the judge call continues in its worker thread until it ends
([#10246](https://github.com/marin-community/marin/issues/10246)). `check` rejects a judge task with a verifier
machine, a judge task whose answer is not in the conversation, such as a file, a judge task with no connection when
`VERIFYIT_JUDGE_BASE_URL` is not set, and a judge task with no model.

Group grading belongs to the caller.

The task's answer format extracts text, number, JSON, and final-action submissions from the final conversation.
A malformed submission receives `Outcome.SUBMISSION_FAILURE` with reward 0.
File submissions use captured workspace files.
The engine does not capture state, so `check` rejects a graded `state` task for every harness.
A `VerifyitGrader` with a placement cannot grade a `native_action` answer.

A `ScriptGrader` declares a command, a placement, an answer path, a conversation path, and a reward source.
The grading machine receives the extracted answer at `answer_path`.
It receives the conversation as OpenAI-style chat-message JSON at `conversation_path`, by default `/tests/conversation.json`.
The verifier deadline controls the full grading phase.

| Reward source | Result | Origin / reason |
| --- | --- | --- |
| `StdoutReward` | Zero exit code and one finite number on standard output | Marin API choice: simple graders without reward files |
| `ExitCodeReward` | Reward 1 for zero exit code, otherwise reward 0 | Marin API choice: pass/fail shell checks |
| `FileReward` | The first existing file supplies the scalar grade | Verifiers that write reward files |

`FileReward` accepts a number or a JSON object with the configured numeric key.
A JSON object's `detail` object becomes the grade detail.
A malformed first file is a grading failure. Grading does not try a lower-priority file.
The optional `pass_above` threshold supplies a separate pass/fail result.
Grading removes existing reward files before the grader command executes.
A valid reward file can supply a grade after a nonzero exit code. A command timeout has no grade.
`RewardFileFormat.VERDICT_JSON` requires a zero exit code and reads Verifyit's
structured verdict, retaining scored, invalid-task and infrastructure-error
outcomes with their details. A scripted judge declares `ScriptGrader.judge`.
The runtime stages `/tests/judge.toml` and sets the judge connection for the verifier.
A fresh Daytona verifier receives a machine-local endpoint. Its requests are forwarded through the host client, where the upstream key stays.

`GradeResult.failure` identifies timeout, execution failure, missing reward, empty reward, or invalid reward.
An incorrect answer receives a numeric grade. A grading failure has no reward.
Score bounds describe the grader's native range.

Script grading requires a separate machine: a sandbox of a prebuilt, digest-pinned grader image, or a local machine whose host builds the grader's packages lock.
Shellbox's generic image-builder API remains available outside this task path.
SWE tasks require prebuilt images and initialize `refs/taskcompendium/base` before inference.
Patch collection compares the final index with that revision, including agent commits and new files.

## Exact-token contract

The model callable accepts `ModelRequest` and returns `ModelTurn` with a parsed assistant message and exact served token IDs.
`ModelRequest.messages` contains public messages. After the first turn, `ModelRequest.continuation` holds the
earlier served tokens, which the next prompt must keep unchanged, and the index of the assistant message where
they end. The transport tokenizes only the messages after that index and appends their tokens.
If `Prompt.token_ids` or the `token_ids` of `reply` is set, `ModelRequest.prompt_token_ids` carries that exact
prompt to the model transport, and the request has no continuation. The returned turn must report the same
prompt tokens. Under `TraceMode.EXACT_TOKENS`, the pinned tokens of a `reply` must start with the served
tokens. If they do not, the session sends no request, and the engine raises `RolloutContractError`.
`ModelTurn.prompt_token_ids` contains the exact prompt sent to inference. `response_token_ids` contains the sampled response.
Optional log probabilities align with response tokens.
A continuation prompt preserves the full served prefix, including earlier response tokens.
The engine rejects changed prefixes, empty response evidence, and misaligned log probabilities.

`Rollout` contains the run ID, the conversations, the stop reason, metrics, and run outputs. Each
`ConversationRecord` holds its chat, token IDs, loss mask, optional log probabilities, and per-step records.
`GradedRollout` pairs the rollout with the grade.
`prompt_token_ids` contains the conversation's first prompt. `response_token_ids` contains subsequent model responses and intervening observation tokens.
The loss mask and log probabilities align with `response_token_ids`, which excludes the initial prompt.
Model tokens have loss mask 1. Observation tokens have mask 0 and log probability 0.
The caller applies its training and failure policies when it projects the record.
Each `start` begins a new `ConversationRecord` with a fresh prefix check. The rollout keeps the earlier
conversations, and the trainer selects what to train on. Final grading receives the last conversation that
has a model turn.

`GenerationLimitReached` retains rendered prompt tokens when the model cannot start another response.
A server that rejects the prompt without rendering it supplies no tokens, so the adapter passes an empty tuple.
The engine records these tokens only when no turn of the conversation completed.
The engine grades completed state with stop reason `length`.
It does not add an oversized observation to retained response evidence.

A model adapter reports `stop_reason="length"` for every response that ends on its output token budget.
This includes a response that the server's tool parser reports as tool calls; vLLM's GLM tool parser reports such a response with finish reason `tool_calls`.
`ChatModel` with a `context_window` also reports `length` for a `tool_calls` response whose prompt and completion tokens fill that window.
The shell harness does not execute tool calls from a `length` response.

SkyRL's model client replaces a lone surrogate in tool-call arguments with U+FFFD, because the tokenizer cannot
encode a lone surrogate in the next turn. Response token IDs do not change.

## Trace modes

`TaskRolloutSpec.trace` selects the evidence that the engine records.
`TraceMode.EXACT_TOKENS`, the default, enforces the exact-token contract above.
`TraceMode.MESSAGES` lets a model behind a chat endpoint drive a rollout for evaluation, task validation, or data collection.
Chat endpoints re-tokenize the conversation for every request, so the exact-token contract cannot hold there:
on GLM-5.3 behind the Orion router, 2 of 7 recorded 7-turn ShellSim rollouts failed it on a single non-canonical sampled token.
The engine sends no `continuation` and skips the prefix, token-evidence, and log-probability checks.
It still checks token replay: a chat endpoint cannot serve `Prompt.token_ids` or the `token_ids` of `reply`,
so a `MESSAGES` rollout whose harness pins prompt tokens raises `RolloutContractError`
unless the model reports serving exactly those tokens.
A model may return a `ModelTurn` with empty token fields and `logprobs=None`.
The engine keeps the token IDs a model does report: each `ConversationRecord.prompt_token_ids` is its first prompt,
`response_token_ids` is the last served sequence after it, and both are informational only.
The loss mask is all zeros with one value per response token, and `logprobs` is `None`.
Every `MESSAGES` record, including an empty or interrupted one, carries `metrics["trace"] = "messages"`.
Messages, steps, stop reasons, and grades are unchanged.
Do not train on `MESSAGES` rollouts; reject records that carry the `trace` metric.

## Check tasks through the production worker

`cloud.iris.check_tasks` runs a bounded TaskSpec cohort through the actual SkyRL
`SourceTaskDataset`, `TaskRolloutWorkerSpec.build`, and `TaskRolloutWorker.generate`.
It preserves the worker's harness binding, machine factories, retries, grading,
FineStore archive and shutdown. A hosted OpenAI-compatible policy replaces the
inference-engine client; no vLLM server, policy weights or trainer is started.
The worker rejects training requests and training-batch projection in this mode.

Run inside an Iris CPU job that can reach the endpoint, with its credentials and
the configured Daytona credentials supplied as named secrets:

```bash
uv run --frozen --project vendor/skyrl --extra cpu python -m cloud.iris.check_tasks \
  --tasks ./cohort.parquet --limit 1 \
  --output s3://REGIONAL_BUCKET/checks/FRESH_CHECK_ID \
  --endpoint-job /OWNER/RELAY_JOB --model SERVED_MODEL \
  --api-key-env MODEL_API_KEY \
  --tokenizer-revision PINNED_POLICY_TOKENIZER_REVISION
```

Alternatively, pass `--base-url https://provider.example/v1`. Use bounded input
files: `--limit` selects rows after the production loader prepares and filters
its input, not before acquisition. The loading tokenizer comes from the policy
configuration; its counts are not evidence of the hosted model's served tokens.

Pass `--launch-config resolved-launch.yaml` to preserve a particular deployment's
agent and machine settings. Without a launch document, the checker uses SkyRL's
configuration defaults, enables ShellSim, Daytona and local factories in that
order, fills Linux task allocations from the standard image-verifier resource
budget, and selects the dedicated RL Daytona account. This default
check is not a reproduction of every production preset. `resolved_config.json`
and `inputs.json` record the settings, selected harness, task image and grader.
The checker does not add shell capability, select Pi by inference, repair an
image or remove unsupported TaskSpec fields. Requirements that the production
loader or selected agent cannot satisfy remain failures. A configured agent that
needs `/tokenize` must have that service at its model endpoint; tokenization
failure does not trigger a harness fallback.

Check identity and output paths are fresh, the trace is `messages`, and behavior
logprobs are disabled. `--max-output-tokens` explicitly changes the hosted reply
budget; otherwise the recipe's budget applies. A separate `--http-timeout` is
optional: task deadlines apply when it is omitted. Nonstandard sampling options
are forwarded to the endpoint; rejected options remain failures rather than
triggering a different model or harness.

Outputs include native FineStore rollout records, raw results, timing CSV,
resolved settings and exact owned Daytona IDs. Cleanup checks use the evaluation
deployment's account, including `evaluation_backend_options` overrides, and the
worker's context shutdown must complete successfully. The timing CSV records completed
HTTP model-call wall-time, not server GPU time; unknown serving metadata stays
null. A graded zero is not proof that the verifier ran correctly or that the task
is usable. Inspect the conversation, execution failures and grader evidence, and
independently check cleanup of the recorded sandbox IDs before scaling.

### Diagnose and test a repair hypothesis

The checker writes structured `diagnostics.json` and `summary.json`, not just
rewards. Findings separate missing workspace actions under the resolved shell
harness, invalid TaskSpecs, runtime bindings, machine/agent/model failures,
grader failures, cleanup failures and exhausted budgets. A graded non-pass with
no explanatory evidence is `unresolved_non_pass`, not a proven task defect.
The missing-action rule does not apply to Pi or other agents that supply their
own tools. Attribution to task author, converter or deployment remains unresolved
until there is evidence to distinguish them.

Add `--remediate` to permit one allowlisted repair hypothesis per task. The first
rule, `declare-shell-action-v1`, adds an explicit shell capability to a separate
Linux workspace-task candidate only when the configured shell harness offers no
actions. It never changes instructions, images, resources, grading programs or
runtime limits. Provider, grader and cleanup failures are not repaired by guessing
at task changes. Unknown failures have no automatic patch.

The original spec, digest, native attempt and findings are retained. Each proposed
candidate has its own Parquet artifact, digest and normalization-change ledger.
It is reloaded through the same production loader, then, if admitted, rerun through
the same worker and configuration. A loader exclusion is `input_budget_exceeded`:
the pipeline reports the remediation as blocked instead of truncating the prompt
or widening its limit. A temporary local copy points back to the durable candidate
artifact in the native archive's input provenance.

Repair statuses are `not_attempted`, `blocked`, `not_fixed`, `inconclusive`, or
`verified_for_probe`. Verification requires the original interface gap to be gone,
a successful native shell observation (not merely a requested tool call), a full
positive verdict from the unchanged grader and confirmed cleanup. Native teardown
errors remain blockers even if a later provider query shows the container absent.
A non-passing rerun alone does not establish that a patch was wrong.

Completed reports use `assessment_completed: true` independently of task success.
`original_gate` is `findings_require_review` or `no_error_observed`. Add
`--require-healthy` to exit 2 when original-task findings need review; pipeline
failures remain nonzero and retain a classified `failure.json`. No repair changes
the original artifact, admits a source or clears held-out grader controls:
`qualification` remains `not_admitted`, and `grader_controls` is `not_run`.

## Run an agent

A managed agent is one `run_task` call. A registered harness is the agent program, the model is its endpoint, and
the task holds the work. A task with `NoGrader` gets an unavailable grade. An `AgentHarness` program reads
`context.limits`.

`ChatModel` from `rolloutengine.chat` serves an OpenAI-compatible chat endpoint and needs
`trace=TraceMode.MESSAGES`. Prompt options replace its `max_tokens` and its `extra_body` keys; `max_tokens=None`
sends no output limit. Its `context_window`, when set, turns a `tool_calls` response that fills the window into a
`length` stop. It sets `model`, `messages`, `stream`, and `n` itself. A response without `usage` is a model failure.
A 400 response that reports an exceeded context length raises `ContextRejected`, so a harness that recovers from
context rejections receives `ContextWindowExceeded`; other harnesses fail with the original `BadRequestError`.

```python
engine = RolloutEngine({}, {"agent": ShellHarness(command_timeout=None, tools={"lookup/v1": lookup})})
spec = TaskRolloutSpec(
    task=task, harness="agent", task_machine=None, verifier_machine=None, limits=limits, trace=TraceMode.MESSAGES
)
async with openai.AsyncOpenAI(base_url=base_url, api_key=api_key) as client:
    result = await engine.run_task(spec, ChatModel(client, "glm-5.3", max_tokens=32_768))
```

For many agents, run the attempts in an `asyncio.TaskGroup` with a `Semaphore`. In each attempt, catch
`GradedRolloutInterrupted` and keep `GradedRollout(interrupted.rollout, interrupted.grade)`: its
`rollout.failure` holds the error message. An exception that the engine does not keep in one attempt, such as
`RolloutContractError`, cancels the group. Across processes, each Zephyr worker makes its own engine, model, and
judge connection.

## Use

The task's `answer_format` controls final-answer extraction and model-visible submission instructions.
`rolloutengine.harness.shell.task_prompt(task, shell_tool, provider_tools)` renders the first prompt: the public messages, with the format's instruction and tools for text, number, JSON, and native-action answers.

Construct a `TaskRolloutSpec`, and check it with `RolloutEngine.check` before you start a batch. The
[rollout tests](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/tests/test_rollout.py) contain executable examples.
One engine serves every attempt; each run passes its model:

```python
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import GradedRollout, Model, TaskRolloutSpec
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend

deployment = ShellboxConfig(order=(Backend.DOCKER, Backend.SHELLSIM))
engine = RolloutEngine(
    deployment.context(),
    {"shellbox": ShellHarness(command_timeout=30)},
)


async def run_task(spec: TaskRolloutSpec, model: Model) -> GradedRollout:
    return await engine.run_task(spec, model)
```

From the Marin repository root, with the test environment installed:

```bash
task_test_prefix=$(mktemp -d -t taskcompendium-tests.XXXXXX)
MARIN_PREFIX="$task_test_prefix" uv run --frozen --no-sync pytest lib/taskcompendium/tests -q -n 0
uv run --package marin-rolloutengine --frozen --group test pytest lib/rolloutengine/tests -q
```

CPU tests use ShellSim and model or HTTP fixtures. A live GPU run and a real container backend require separate validation.

Agent harness tests replay recorded transcripts with `rolloutengine.test_support`. `ReplayEndpoint` answers each
model request with the next recorded response, `ReplayMachine` answers each machine command with the next recorded
result, and `replay_rollout` runs a harness against both. A test compares the requests and commands that the
harness sent with the recorded ones. The Terminus-2, Pi and mini-swe-agent transcripts under
`lib/rolloutengine/tests/fixtures/` record Harbor's agents; each file names its Harbor revision in `recorded_from`.

The local curation-to-rollout check runs QUICK conversion, reloads TaskSpecs from Parquet,
and grades scripted correct and incorrect answers in bubblewrap:

```bash
uv run --no-sync pytest experiments/post_training/task_curation/tests/test_rollout_e2e.py \
  -m manual -n 0 -o asyncio_mode=auto
```

It uses the prepared repository environment (including Verifyit, pytest and typer) in place of
source images. It exercises conversion, tool bindings, capture and grading; it does not build
images or test inference transport. The host must permit bubblewrap namespaces and the
agent/grader user separation. It runs locally until that requirement is established in CI.
