# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Input and report helpers used by the SQLite evaluation commands."""

import json
import sys


def load_jsonl(file_path):
    try:
        with open(file_path, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]
    except (OSError, ValueError) as error:
        sys.exit(f"Failed to load JSONL file: {error}")


def split_field(data, field_name):
    """Return the field as a list without altering its SQL text."""
    value = data.get(field_name)
    if isinstance(value, list):
        return value
    return [value] if isinstance(value, str) and value else []


def save_report_and_status(
    report_file_path,
    question_test_case_results,
    data_list,
    number_of_execution_errors,
    number_of_timeouts,
    number_of_assertion_errors,
    overall_accuracy,
    timestamp,
    big_logger,
):
    """Write the evaluation report and attach the computed verdicts to the input."""
    error_types = (
        ("evaluation_phase_execution_error", "Execution Error"),
        ("evaluation_phase_timeout_error", "Timeout Error"),
        ("evaluation_phase_assertion_error", "Assertion Error"),
    )
    total_errors = number_of_execution_errors + number_of_timeouts + number_of_assertion_errors
    with open(report_file_path, "w", encoding="utf-8") as report:
        report.write(
            "--------------------------------------------------\n"
            "BIRD CRITIC Stack Overflow Result Statistics (SQLite):\n"
            f"Number of Instances: {len(data_list)}\n"
            f"Number of Execution Errors: {number_of_execution_errors}\n"
            f"Number of Timeouts: {number_of_timeouts}\n"
            f"Number of Assertion Errors: {number_of_assertion_errors}\n"
            f"Total Errors: {total_errors}\n"
            f"Overall Accuracy: {overall_accuracy:.2f}%\n"
            f"Timestamp: {timestamp}\n\n"
        )
        for data, result in zip(data_list, question_test_case_results, strict=True):
            failed = ", ".join(result["failed_test_cases"]) or "None"
            errors = "".join(f" | Eval Phase: {label}" for flag, label in error_types if result.get(flag))
            report.write(
                f"Question_{result['instance_id']}: "
                f"({result['passed_test_cases']}/{result['total_test_cases']}) test cases passed, "
                f"failed test cases: {failed}{errors}\n"
            )
            data["status"] = result["status"]
            data["error_message"] = result.get("error_message")

        executable = [
            result for result in question_test_case_results if not any(result.get(flag) for flag, _ in error_types[:2])
        ]
        assertion_errors = [r for r in executable if r.get("evaluation_phase_assertion_error")]
        successes = [r for r in executable if r["status"] == "success"]
        report.write(
            "\n==================================================\n"
            "EXECUTION STATISTICS:\n"
            "==================================================\n"
            f"Total Executable Instances (no syntax/execution errors): {len(executable)}\n"
            f"Executable Instances with Assertion Errors: {len(assertion_errors)}\n"
            f"Executable Instances Successfully Passed: {len(successes)}\n\n"
        )
        for title, results in (
            ("Executable Instance IDs", executable),
            ("Executable Instances with Assertion Errors", assertion_errors),
            ("Executable Instances Successfully Passed", successes),
        ):
            if results:
                report.write(f"{title}:\n")
                for index, result in enumerate(results, 1):
                    report.write(f"  {index}. {result['instance_id']}\n")
                report.write("\n")

    big_logger.info(f"Saved report to {report_file_path}")
