"""The driver behind ``test_required_paths.py``: a command run in the shared
interpreter ends as it would in its own."""

from __future__ import annotations

from pathlib import Path

from tests.unit.scripts import command_driver
from tests.unit.scripts.command_driver import run_all

_SAY_HELPER = "import helper, sys\nprint(helper.NAME, *sys.argv[1:])\n"


def _script(folder: Path, name: str, source: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(source, encoding="utf-8")
    return str(folder / name)


def test_two_folders_helpers_of_one_name_are_not_mixed_up(tmp_path):
    lines = []
    for folder in ("one", "two"):
        _script(tmp_path / "scripts" / folder, "helper.py", f"NAME = {folder!r}\n")
        lines.append([_script(tmp_path / "scripts" / folder, "say.py", _SAY_HELPER), "--flag"])

    ended = run_all(lines, tmp_path)

    assert [(end.code, end.stdout) for end in ended] == [(0, "one --flag\n"), (0, "two --flag\n")]


def test_an_exit_and_a_crash_end_with_the_interpreter_s_code_and_stderr(tmp_path):
    refused = _script(tmp_path, "refused.py", "import argparse\n"
                      "p = argparse.ArgumentParser()\np.add_argument('--x', required=True)\n"
                      "p.parse_args()\n")
    message = _script(tmp_path, "message.py", "raise SystemExit('no such run')\n")
    crash = _script(tmp_path, "crash.py", "import os, sys\nos.environ['LEFT'] = '1'\n1 / 0\n")
    left = _script(tmp_path, "left.py", "import os\nprint('LEFT' in os.environ)\n")

    ended = run_all([[refused], [message], [crash], [left]], tmp_path)

    assert [end.code for end in ended] == [2, 1, 1, 0]
    assert "--x" in ended[0].stderr
    assert ended[1].stderr == "no such run\n"
    assert "ZeroDivisionError" in ended[2].stderr
    assert ended[3].stdout == "False\n"


def test_a_command_that_ends_the_interpreter_costs_the_others_nothing(tmp_path):
    dies = _script(tmp_path, "dies.py", "import os\nos._exit(2)\n")
    fine = _script(tmp_path, "fine.py", "print('fine')\n")

    ended = run_all([[fine], [dies], [fine]], tmp_path)

    assert [end.code for end in ended] == [0, None, 0]
    assert "ended or outlasted" in ended[1].stderr


def test_a_command_that_does_not_end_is_given_up(tmp_path, monkeypatch):
    monkeypatch.setattr(command_driver, "CHILD_SECONDS", 2)
    hangs = _script(tmp_path, "hangs.py", "import time\ntime.sleep(60)\n")
    fine = _script(tmp_path, "fine.py", "print('fine')\n")

    ended = run_all([[hangs], [fine]], tmp_path)

    assert [end.code for end in ended] == [None, 0]
