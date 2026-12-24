#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic graders for SiliconGym hardware-design tasks.

CodeV-R1 rows use the generated equivalence testbench (Icarus Verilog) over the
released golden RTL and port metadata. ChipSeek rows compile the candidate against
the released verification testbench. The remaining small families are checked by
syntax compilation (or non-empty text for EDAFlowQA).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from itertools import combinations, product
from pathlib import Path

REWARD = Path("/logs/verifier/reward.txt")
CONVERSATION = Path("/tests/conversation.json")
TASK = Path("/tests/task.json")
REFERENCE_TIMEOUT_SECONDS = 60


def _assistant_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(part.get("text") or part.get("content") or "") for part in content if isinstance(part, dict)
            )
    return ""


def _extract_block(text: str, tag: str) -> str | None:
    match = re.findall(rf"```{tag}\s*([\s\S]*?)\s*```", text)
    if match:
        return match[-1]
    if tag in {"verilog", "python"}:
        match = re.findall(r"```\s*([\s\S]*?)\s*```", text)
        if match:
            return match[-1]
    return None


def _verilog_code(text: str) -> str | None:
    for tag in ("verilog", "systemverilog"):
        block = _extract_block(text, tag)
        if block is not None:
            return block
    if re.search(r"\bmodule\b", text):
        return text
    return None


def _workspace_file(info: dict, read_paths: tuple[str, ...] = ()) -> str | None:
    relative = str(info.get("path") or "")
    candidates = [relative] if relative else []
    candidates.extend(read_paths)
    for candidate in candidates:
        if not candidate:
            continue
        for root in (Path("/app"), Path("/")):
            path = root / candidate
            if path.is_file():
                return path.read_text(encoding="utf-8", errors="replace")
    return None


def _candidate_text(conversation: list[dict], info: dict, *, allow_workspace: bool = True) -> str | None:
    candidate = _assistant_text(conversation)
    block = _verilog_code(candidate) or _extract_block(candidate, "python")
    if block is not None:
        return block
    if allow_workspace:
        file_text = _workspace_file(info)
        if file_text:
            return file_text
    return candidate or None


def _process_verilog(code: str, suffix: str) -> str:
    note_pattern = r"(//[^\n]*|/\*[\s\S]*?\*/)"
    new_code = re.sub(note_pattern, "", code)
    new_code = re.sub(r"(?:\s*?\n)+", "\n", new_code)
    module_def_pattern = (
        r"(module\s+)([a-zA-Z_][a-zA-Z0-9_\$]*|\\[!-~]+?(?=\s))"
        r"(\s*\#\s*\([\s\S]*?\))?(\s*(?:\([^;]*\))?\s*;)([\s\S]*?)?(endmodule)"
    )
    module_defs = re.findall(module_def_pattern, new_code, re.DOTALL)
    module_names = [match[1] for match in module_defs]
    for submodule in module_names:
        instance_pattern = (
            rf"({re.escape(submodule)})(\s+)(\#\s*\([\s\S]*?\)\s*)?"
            r"([a-zA-Z_][a-zA-Z0-9_\$]*|\\[!-~]+?(?=\s))(\s*(?:\([^;]*\))?\s*;)"
        )
        new_code = re.sub(instance_pattern, rf"\1{suffix}\2\3\4\5", new_code)
    return re.sub(module_def_pattern, rf"\1\2{suffix}\3\4\5\6", new_code)


def _generate_testbench(info: dict, golden_top: str, gate_top: str) -> str:
    input_port_width = info["input_port_width"]
    output_port_width = info["output_port_width"]
    clock_port_polarity = info["clock_port_polarity"]
    reset_port_polarity_sync = info["reset_port_polarity_sync"]
    golden_suffix, gate_suffix = "_gold", "_gate"
    reset_port_names = {port[0] for port in reset_port_polarity_sync}
    if len(clock_port_polarity) > 1:
        raise ValueError("multiple clock ports are not supported")
    clock_port_name = clock_port_polarity[0][0] if clock_port_polarity else None
    clock_port_edge = clock_port_polarity[0][1] if clock_port_polarity else None
    input_port_names = [port[0] for port in input_port_width]
    output_port_names = [port[0] for port in output_port_width]
    input_defs = "\n    ".join(f"reg [{width-1}:0] {port}_in ;" for port, width in input_port_width)
    gold_output_defs = "\n    ".join(f"wire [{width-1}:0] {port}{golden_suffix} ;" for port, width in output_port_width)
    gate_output_defs = "\n    ".join(f"wire [{width-1}:0] {port}{gate_suffix} ;" for port, width in output_port_width)
    trigger_assign = (
        "\n    always @(*) begin\n        #5; trigger = ~( "
        + " & ".join([f"{port}{golden_suffix} === {port}{gate_suffix}" for port in output_port_names] + ["1'b1"])
        + " );\n    end\n"
    )
    gold_port_mappings = ",\n        ".join(
        [f".{port}( {port}_in )" for port in input_port_names]
        + [f".{port}( {port}{golden_suffix} )" for port in output_port_names]
    )
    gate_port_mappings = ",\n        ".join(
        [f".{port}( {port}_in )" for port in input_port_names]
        + [f".{port}( {port}{gate_suffix} )" for port in output_port_names]
    )
    randomize_inputs_lines = "\n            ".join(
        f"{port}_in = {{{', '.join(['$random(seed)'] * ((width + 31) // 32))}}};"
        for port, width in input_port_width
        if port not in [clock_port_name, *reset_port_names]
    )
    randomize_inputs_task = (
        "// task to generate random inputs\n    task randomize_inputs;\n        begin\n            "
        f"{randomize_inputs_lines}\n        end\n    endtask\n"
    )
    grouped: dict[str, list[tuple[str, int, int]]] = {}
    for port, polarity, sync in reset_port_polarity_sync:
        grouped.setdefault(port, []).append((port, polarity, sync))
    reset_combinations = []
    for count in range(1, len(grouped) + 1):
        for ports in combinations(grouped.keys(), count):
            for polarities_syncs in product(*[grouped[port] for port in ports]):
                reset_combinations.append(list(polarities_syncs))
    reset_tasks = []
    for index, reset_comb in enumerate(reset_combinations):
        sync_lines, async_lines, unset_lines = [], [], []
        for port, polarity, sync in reset_comb:
            (sync_lines if sync else async_lines).append(f"{port}_in = {polarity};")
            unset_lines.append(f"{port}_in = {0 if polarity == 1 else 1};")
        reset_lines = (
            (
                "\n            ".join(sync_lines)
                + "\n            # 10; toggle_clock; # 10; toggle_clock;\n            "
                + "\n            ".join(unset_lines)
            )
            if sync_lines
            else "\n            ".join(async_lines + unset_lines)
        )
        reset_tasks.append(f"task reset_{index};\n        begin\n            {reset_lines}\n        end\n    endtask\n")
    toggle_clock_task = (
        f"// Task to toggle {clock_port_name}_in\n    task toggle_clock;\n        begin\n"
        f"            {clock_port_name}_in = ~{clock_port_name}_in ;\n        end\n    endtask\n"
        if clock_port_name
        else ""
    )
    count_errors_task = (
        "// Task to count errors\n    task count_errors;\n        begin\n"
        "            if (trigger === 1'b1) begin\n                num_errors = num_errors + 1;\n            end\n"
        "            num_all = num_all + 1;\n        end\n    endtask\n"
    )
    random_reset_task = (
        "// Task for random reset\n    task random_reset;\n        begin\n            "
        + "\n            ".join(f"{port}_in = $random(seed);" for port in reset_port_names)
        + "\n        end\n    endtask\n"
        if reset_port_names
        else ""
    )
    initial_block_lines = [
        "// initial block for random tests and targed tests",
        "initial begin",
        '    if (!$value$plusargs("seed=%d", seed)) seed = 0;',
        '    if (!$value$plusargs("outerLoopNum=%d", outerLoopNum)) outerLoopNum = 100;',
        '    if (!$value$plusargs("innerLoopNum=%d", innerLoopNum)) innerLoopNum = 1000;',
        (f"    {clock_port_name}_in = {0 if clock_port_edge else 1};" if clock_port_name else ""),
        "    repeat (outerLoopNum) begin",
        "        random_reset;" if reset_port_names else "",
        "        #100; count_errors;",
        "        repeat (innerLoopNum) begin",
        "            #100; randomize_inputs;",
        "            #100; toggle_clock;" if clock_port_name else "",
        "            #100; count_errors;",
        "        end",
        "    end",
    ]
    if reset_port_names:
        initial_block_lines.append("    #100;")
        for index in range(len(reset_tasks)):
            initial_block_lines.extend(
                [
                    "    repeat (outerLoopNum) begin",
                    f"        reset_{index};",
                    "        #100; count_errors;",
                    "        repeat (innerLoopNum) begin",
                    "            #100; randomize_inputs;",
                    "            #100; toggle_clock;" if clock_port_name else "",
                    "            #100; count_errors;",
                    "        end",
                    "    end",
                ]
            )
    initial_block_lines += [
        '    $display("Number of all tests:  %d", num_all);',
        '    $display("Number of errors:     %d", num_errors);',
        '    $display("Error rate: %.8f", num_errors/num_all);',
        "    if (num_errors == 0) begin",
        '        $display("All tests passed.");',
        "    end",
        "    $finish;",
        "end",
    ]
    initial_block = "\n    ".join(initial_block_lines)
    reset_task_code = "".join(reset_tasks) if reset_port_names else ""
    return f"""

module testbench;
    {input_defs}
    {gold_output_defs}
    {gate_output_defs}

    reg trigger;
    real num_all = 0;
    real num_errors = 0;
    integer seed;
    integer outerLoopNum;
    integer innerLoopNum;

    {golden_top}{golden_suffix} gold (
        {gold_port_mappings}
    );
    {gate_top}{gate_suffix} gate (
        {gate_port_mappings}
    );
    {trigger_assign}
    {toggle_clock_task}
    {reset_task_code}
    {random_reset_task}
    {randomize_inputs_task}
    {count_errors_task}
    {initial_block}
endmodule
"""


def grade_verilog(candidate: str, info: dict, workdir: Path) -> bool:
    code = _verilog_code(candidate)
    if code is None:
        return False
    workdir.mkdir(parents=True, exist_ok=True)
    reference_code = str(info["code"])
    golden_top = str(info.get("top") or _top_module(reference_code))
    gate_top = _top_module(code) or golden_top
    (workdir / "gate.v").write_text(_process_verilog(code, "_gate"), encoding="utf-8")
    tb = _generate_testbench(info, golden_top, gate_top)
    (workdir / "tb.v").write_text(_process_verilog(reference_code, "_gold") + "\n" + tb, encoding="utf-8")
    try:
        compile_result = subprocess.run(
            [
                "iverilog",
                "-g2012",
                "-o",
                str(workdir / "tb.vvp"),
                "-s",
                "testbench",
                str(workdir / "tb.v"),
                str(workdir / "gate.v"),
            ],
            capture_output=True,
            timeout=REFERENCE_TIMEOUT_SECONDS,
        )
        if compile_result.returncode != 0:
            return False
        sim = subprocess.run(
            [str(workdir / "tb.vvp"), "+seed=0", "+outerLoopNum=100", "+innerLoopNum=1000"],
            capture_output=True,
            timeout=REFERENCE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return sim.returncode == 0 and "All tests passed." in sim.stdout.decode("utf-8", errors="replace")


def _top_module(code: str) -> str | None:
    names = re.findall(r"\bmodule\s+([a-zA-Z_][a-zA-Z0-9_\$]*)", code)
    return names[0] if names else None


def _bits(value: object, width: int, signed: bool = False) -> str:
    if isinstance(value, str):
        return value.lower()
    number = int(value or 0)
    if signed and number < 0:
        number = (1 << width) + number
    return format(number & ((1 << width) - 1), f"0{width}b")


def grade_python(candidate: str, info: dict, workdir: Path) -> bool:
    code = _extract_block(candidate, "python") or (candidate if "class TopModule" in candidate else None)
    if code is None:
        return False
    workdir.mkdir(parents=True, exist_ok=True)
    candidate_path = workdir / "solution.py"
    candidate_path.write_text(code, encoding="utf-8")
    runner = r"""
import json, sys, traceback
from pathlib import Path
sys.path.insert(0, sys.argv[1])
info = json.loads(Path(sys.argv[2]).read_text())
try:
    import solution
    model = solution.TopModule()
    ports = info["ports"]
    widths = {p["name"]: int(p["width"]) for p in ports}
    signed = {p["name"]: bool(p.get("signed", False)) for p in ports}
    def bits(value, width, is_signed=False):
        if isinstance(value, str):
            return value.lower()
        number = int(value or 0)
        if is_signed and number < 0:
            number = (1 << width) + number
        return format(number & ((1 << width) - 1), f"0{width}b")
    for inputs, expected in zip(info["inputs"], info["trace"], strict=True):
        actual = model.eval(dict(inputs))
        if not isinstance(actual, dict):
            raise ValueError("eval must return a dict")
        for name, want in expected.items():
            raw = bits(actual.get(name), widths[name], signed[name])
            target = bits(want, widths[name], signed[name])
            if len(raw) != len(target):
                raise ValueError("output width mismatch")
            for a, b in zip(raw, target):
                if b not in "xz" and a != b:
                    raise ValueError(f"{name}: {raw} != {target}")
except Exception:
    traceback.print_exc()
    raise SystemExit(1)
"""
    runner_path = workdir / "runner.py"
    runner_path.write_text(runner, encoding="utf-8")
    (workdir / "task.json").write_text(
        json.dumps(
            {
                "ports": info["ports"],
                "inputs": info["inputs"],
                "trace": info["trace"],
            }
        ),
        encoding="utf-8",
    )
    try:
        result = subprocess.run(
            [sys.executable, str(runner_path), str(workdir), str(workdir / "task.json")],
            capture_output=True,
            timeout=REFERENCE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def grade_testbench(candidate: str, info: dict, workdir: Path) -> bool:
    code = _verilog_code(candidate)
    if code is None:
        return False
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "candidate.v").write_text(code, encoding="utf-8")
    (workdir / "testbench.sv").write_text(str(info["testbench"]), encoding="utf-8")
    try:
        compile_result = subprocess.run(
            [
                "iverilog",
                "-g2012",
                "-o",
                str(workdir / "sim.vvp"),
                "-s",
                "testbench",
                str(workdir / "candidate.v"),
                str(workdir / "testbench.sv"),
            ],
            capture_output=True,
            timeout=REFERENCE_TIMEOUT_SECONDS,
        )
        if compile_result.returncode != 0:
            return False
        sim = subprocess.run(
            [str(workdir / "sim.vvp")],
            capture_output=True,
            timeout=REFERENCE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if sim.returncode != 0:
        return False
    output = sim.stdout.decode("utf-8", errors="replace")
    if "pass" in output.lower():
        return True
    match = re.search(r"Mismatches: ([0-9]*) in ([0-9]*) samples", output)
    return bool(match and int(match.group(1)) == 0)


def grade_text(candidate: str, _info: dict, _workdir: Path) -> bool:
    return bool(candidate.strip())


def grade_tb_generation(candidate: str, info: dict, workdir: Path) -> bool:
    code = _verilog_code(candidate)
    if code is None:
        return False
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "candidate.sv").write_text(code, encoding="utf-8")
    (workdir / "golden.sv").write_text(str(info["golden"]), encoding="utf-8")
    (workdir / "mutant.sv").write_text(str(info["mutant"]), encoding="utf-8")

    def run(dut: str, name: str) -> bool | None:
        binary = workdir / f"{name}.vvp"
        try:
            compiled = subprocess.run(
                [
                    "iverilog",
                    "-g2012",
                    "-o",
                    str(binary),
                    "-s",
                    "tb",
                    str(workdir / "candidate.sv"),
                    str(workdir / dut),
                ],
                capture_output=True,
                timeout=REFERENCE_TIMEOUT_SECONDS,
            )
            if compiled.returncode != 0:
                return False
            event = subprocess.run([str(binary)], capture_output=True, timeout=20)
        except subprocess.TimeoutExpired:
            return None
        except OSError:
            return False
        return event.returncode == 0

    golden_ok = run("golden.sv", "golden")
    if golden_ok is not True:
        return False
    mutant_ok = run("mutant.sv", "mutant")
    return mutant_ok is not True


def grade_json(candidate: str, info: dict, workdir: Path) -> bool:
    expected = info.get("expected")
    if not isinstance(expected, dict):
        return False
    text = candidate.strip()
    answer_file = Path("/runfiles/answer.txt")
    if answer_file.is_file():
        file_text = answer_file.read_text(encoding="utf-8", errors="replace").strip()
        if file_text:
            text = file_text
    if not text:
        return False
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    payloads = [*fenced, text]
    for payload in payloads:
        try:
            actual = json.loads(payload)
        except json.JSONDecodeError:
            start, end = payload.find("{"), payload.rfind("}")
            if start < 0 or end <= start:
                continue
            try:
                actual = json.loads(payload[start : end + 1])
            except json.JSONDecodeError:
                continue
        if isinstance(actual, dict) and json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True):
            return True
    return False


def grade_compile(candidate: str, info: dict, workdir: Path) -> bool:
    workdir.mkdir(parents=True, exist_ok=True)
    sources: list[str] = []
    blocks = re.findall(r"```(?:verilog|systemverilog|sv)?\s*([\s\S]*?)\s*```", candidate)
    code = _verilog_code(candidate)
    if blocks:
        for index, block in enumerate(blocks):
            path = workdir / f"candidate-{index}.sv"
            path.write_text(block, encoding="utf-8")
            sources.append(str(path))
    elif code is not None:
        path = workdir / "candidate.sv"
        path.write_text(code, encoding="utf-8")
        sources.append(str(path))
    else:
        roots = []
        relative = str(info.get("path") or "")
        if relative:
            roots.append(Path("/app") / relative)
        roots.append(Path("/runfiles/rtl"))
        for target in roots:
            if target.is_file():
                sources.append(str(target))
            elif target.is_dir():
                sources.extend(str(p) for p in sorted(target.rglob("*")) if p.suffix in {".v", ".sv"})
        if not sources:
            return False
    module = info.get("module")
    command = ["iverilog", "-g2012", "-o", str(workdir / "code.out")]
    if module:
        command.extend(["-s", str(module)])
    command.extend(sources)
    try:
        result = subprocess.run(command, capture_output=True, timeout=REFERENCE_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def grade(conversation: list[dict], info: dict, workdir: Path) -> bool:
    lang = info.get("lang")
    raw = _assistant_text(conversation)
    candidate = raw if raw.strip() else ""
    if lang == "json":
        if not candidate and not Path("/runfiles/answer.txt").is_file():
            return False
        return grade_json(candidate, info, workdir)
    if not candidate.strip():
        workspace = _workspace_file(info)
        if not workspace:
            return False
        candidate = workspace
    if lang == "python":
        return grade_python(candidate, info, workdir)
    if lang == "chipseek":
        return grade_testbench(candidate, info, workdir)
    if lang == "tb_generation":
        return grade_tb_generation(candidate, info, workdir)
    if lang == "compile":
        return grade_compile(candidate, info, workdir)
    if lang == "text":
        return grade_text(candidate, info, workdir)
    return grade_verilog(candidate, info, workdir)


def main() -> int:
    reward = False
    try:
        conversation = json.loads(CONVERSATION.read_text())
        info = json.loads(TASK.read_text())
        reward = grade(conversation, info, Path("/tmp/rtl-pool-grade"))
    except Exception:
        reward = False
    REWARD.parent.mkdir(parents=True, exist_ok=True)
    REWARD.write_text("1\n" if reward else "0\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
