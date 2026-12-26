# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.task_curation.datasets.tasktrove.cpp_package_audit import (
    AuditReport,
    audit_package,
    installed_frameworks,
    missing_includes,
    requested_class_names,
)


def _package() -> dict[str, bytes]:
    return {
        "instruction.md": b"Create a self-contained library at /app/include/widget.hpp and /app/src/widget.cpp.",
        "environment/Dockerfile": b"FROM gcc:13\nRUN apt-get update && apt-get install -y libgtest-dev\n",
        "tests/test_solution.cpp": (
            b"""
#include <gtest/gtest.h>
#include <doctest/doctest.h>
#include "widget.hpp"
#include "third_party/logger.hpp"
TEST(Widget, Works) {}
"""
        ),
    }


def test_the_audit_resolves_solver_files_and_reports_the_rest():
    audit = audit_package("task", _package())

    assert audit.missing_includes == ("third_party/logger.hpp",)
    assert audit.created_paths == ("include/widget.hpp", "src/widget.cpp")
    assert audit.frameworks == ("doctest", "gtest")


def test_a_framework_the_recipe_does_not_install_is_reported():
    audit = audit_package("task", _package())

    assert audit.uninstalled_frameworks == ("doctest",)
    assert installed_frameworks("RUN apt-get install -y libgtest-dev") == {"gtest"}


def test_the_class_the_task_asks_for_inside_its_test_is_flagged():
    files = _package()
    files["instruction.md"] = b"Implement the `Widget` class with a value method."
    files[
        "tests/test_solution.cpp"
    ] = b"""
#include "widget.hpp"
class Widget {
 public:
  int value() const { return 42; }
  int other() const { return value() + 1; }
};
TEST(Widget, Works) {}
"""

    audit = audit_package("task", files)

    assert requested_class_names(files["instruction.md"].decode()) == {"Widget"}
    assert audit.reference_in_tests


def test_a_test_helper_class_does_not_count_as_reference_code():
    files = _package()
    files[
        "tests/test_solution.cpp"
    ] = b"""
#include "widget.hpp"
class HelperModel {
 public:
  int value() const { return 42; }
};
TEST(Widget, Works) {}
"""

    audit = audit_package("task", files)

    assert not audit.reference_in_tests


def test_missing_includes_ignore_shipped_and_created_names():
    missing = missing_includes(
        '#include "widget.hpp"\n#include "assets/data.json"\n#include "logger.hpp"\n',
        created={"include/widget.hpp"},
        shipped={"data.json"},
    )

    assert missing == ("logger.hpp",)


def test_report_counts_one_row_per_task_and_its_defects():
    report = AuditReport(configs=("config",))
    report.add(audit_package("task", _package()))

    assert report.counts["tasks"] == 1
    assert report.counts["missing_fixtures"] == 1
    assert report.counts["framework_missing:doctest"] == 1
    assert report.examples["missing_fixtures"][0]["task_id"] == "task"
