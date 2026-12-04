#!/usr/bin/env python3
"""Fail CI if a cargo-nextest JUnit report contains skipped tests or zero executed tests."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: check-nextest-junit.py <path-to-junit.xml>", file=sys.stderr)
        return 2
    xml_path = Path(sys.argv[1])
    if not xml_path.is_file():
        print(f"ERROR: JUnit file not found: {xml_path}", file=sys.stderr)
        return 1

    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    total_tests = 0
    total_failures = 0
    total_errors = 0
    skipped_cases: list[str] = []

    for suite in suites:
        total_tests += int(suite.attrib.get("tests", "0"))
        total_failures += int(suite.attrib.get("failures", "0"))
        total_errors += int(suite.attrib.get("errors", "0"))
        suite_name = suite.attrib.get("name", "")
        for tc in suite.findall("testcase"):
            if tc.find("skipped") is not None:
                skipped_cases.append(f"{suite_name}::{tc.attrib.get('name', '<unnamed>')}")

    print(
        f"[check-nextest-junit] tests={total_tests} failures={total_failures} "
        f"errors={total_errors} skipped={len(skipped_cases)}"
    )
    if skipped_cases:
        for case in skipped_cases:
            print(f"[check-nextest-junit] UNEXPECTED SKIP: {case}", file=sys.stderr)
        return 1
    if total_tests == 0 or total_failures > 0 or total_errors > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
