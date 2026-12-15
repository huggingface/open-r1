# Copyright 2025 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Regression tests for the stdout comparison inside code_reward's evaluator.

The evaluator used ``zip(output_lines, expected_lines)`` with an initial
``all_correct = True``. Because ``zip`` stops at the shorter sequence and no
line-count check was performed, a truncated (or over-long) stdout was silently
graded as fully correct, producing a spurious reward of 1.0.
"""

import re
import subprocess
import textwrap
import unittest


def _extract_evaluate_code():
    """Pull the inner evaluate_code function out of rewards.py without importing e2b."""
    import pathlib

    rewards_src = (pathlib.Path(__file__).resolve().parents[1] / "src" / "open_r1" / "rewards.py").read_text()
    m = re.search(r"evaluation_script_template = \"\"\"(.*?)\"\"\"", rewards_src, re.S)
    assert m, "evaluation_script_template not found"
    script = textwrap.dedent(m.group(1))
    # The template stores the line separator as \\n so that f-string rendering
    # yields a real newline at runtime; mirror that here before exec.
    script = script.replace("split('\\\\n')", "split(chr(10))")
    ns = {"subprocess": subprocess}
    # exec only the function definition (stop before `code_snippet = ...`)
    fn_src = script[: script.index("code_snippet =")] if "code_snippet =" in script else script
    exec(fn_src, ns)
    return ns["evaluate_code"]


class TestCodeRewardLineCount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluate_code = staticmethod(_extract_evaluate_code())

    def test_truncated_output_is_not_correct(self):
        # Model prints only the first line; expected has three lines.
        score = self.evaluate_code("print(1)", [{"input": "", "output": "1\n2\n3"}])
        self.assertEqual(score, 0.0)

    def test_extra_output_lines_are_not_correct(self):
        # Model prints an extra line; expected has one.
        score = self.evaluate_code("print(1)\nprint(2)", [{"input": "", "output": "1"}])
        self.assertEqual(score, 0.0)

    def test_exact_match_still_passes(self):
        score = self.evaluate_code(
            "print(1)\nprint(2)\nprint(3)", [{"input": "", "output": "1\n2\n3"}]
        )
        self.assertEqual(score, 1.0)

    def test_empty_test_cases_no_division_by_zero(self):
        self.assertEqual(self.evaluate_code("print(1)", []), 0.0)

    def test_trailing_newline_on_both_sides_still_passes(self):
        # Both stdout and expected carry a terminal newline -> exact match.
        score = self.evaluate_code("print(1)\nprint(2)", [{"input": "", "output": "1\n2\n"}])
        self.assertEqual(score, 1.0)

    def test_trailing_newline_does_not_hide_missing_line(self):
        # A terminal newline on the reference must not mask a truncated output.
        score = self.evaluate_code("print(1)", [{"input": "", "output": "1\n2\n"}])
        self.assertEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
