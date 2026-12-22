# `run_files` — what any command or trainer shares

Everything here is below every other package: `run_files` imports none of them, and each of them may import it. Code belongs here only when commands or trainers of several packages use it and it knows nothing of cards, Forge or a model.

```
run_manifest/          the run.json every file-writing command and script keeps in its run directory
torch_checkpoint.py    save and load a .pt with a dataclass config; the refusal of a file missing an entry
append_only.py         complete-line readers for append-only corpora
atomic_write.py        write a file so a kill leaves the old one whole
flag_types.py          argparse integer types and dataclass-backed flags
dataclass_defaults.py  a dataclass field's default, however the field declares it
torch_training.py      masked policy distributions and per-group gradient clipping
```

`tests/unit/run_files/test_boundaries.py` holds each entry's interface. Only the two entries named `torch_` load torch.

## Rules

- A new subcommand that writes files gets a row in its CLI's `RUN_MANIFESTS` table; `dispatch`, called from that CLI's `main`, does the rest. The fields of `run.json` are in `.claude/skills/artifact-layout/SKILL.md`.
- `annotate_run` adds fields to the running command's own entry in `invocations`, never to the run's top level, which stays the first command's.
- An append-only corpus is read through `append_only`: a killed worker leaves a partial last line or a cut gzip member, which its readers skip.
