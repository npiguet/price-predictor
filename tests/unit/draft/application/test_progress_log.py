"""The line every draft command prints, and durations in it."""

from __future__ import annotations

import re

import pytest

from draft.application.progress_log import format_duration, log


def test_a_line_carries_the_time_it_was_printed(capsys):
    log("  round 3 | margin n/a")
    line = capsys.readouterr().out
    assert re.fullmatch(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\]   round 3 \| margin n/a\n", line)


@pytest.mark.parametrize(("seconds", "text"), [
    (0.4, "0s"), (59.9, "59s"), (60, "1m00s"), (252, "4m12s"), (3599, "59m59s"), (3780, "1h03m"),
])
def test_a_duration_reads_in_its_two_largest_units(seconds, text):
    assert format_duration(seconds) == text
