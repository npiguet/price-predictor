"""``run.json``: the record of what a command or script ran, on which commits and with what outcome.

A CLI keeps one table, subcommand → :class:`Writes` or :data:`READ_ONLY`, and
hands its parsed arguments to :func:`dispatch`; a script runs under
:func:`run_script`; the code underneath adds to the record with
:func:`annotate_run`. Hides the file's fields, how a resumed run extends them,
when a run leaves no record, and how the commits are read.
"""

from run_files.run_manifest._cli import (
    READ_ONLY,
    REFUSAL_DEST,
    ManifestTable,
    Writes,
    dispatch,
    labelled_paths,
    subcommand_names,
    tag_subcommands,
)
from run_files.run_manifest._manifest import (
    MANIFEST_NAME,
    ScriptRun,
    annotate_run,
    git_output,
    refused_run_ids,
    run_script,
)

__all__ = [
    "MANIFEST_NAME",
    "READ_ONLY",
    "REFUSAL_DEST",
    "ManifestTable",
    "ScriptRun",
    "Writes",
    "annotate_run",
    "dispatch",
    "git_output",
    "labelled_paths",
    "refused_run_ids",
    "run_script",
    "subcommand_names",
    "tag_subcommands",
]
