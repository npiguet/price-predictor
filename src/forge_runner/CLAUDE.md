# `forge_runner` — running Forge

Forge's JVMs, the pool of workers a command runs on them, and the record of which Forge and connector a converted tree came from. It imports `run_files` and no other package of ours, and loads no torch. The Java side it starts is `forge-connector/CLAUDE.md`.

```
jvm/                where Forge and the connector JAR are, the java command, one-shot connector runs,
                    the process-tree kill, binding a JVM to this process, custom-card staging
worker_pool/        start, restart, recycle, stop protocol, each slot's log, the status and failure lines
                    read from it, the engine verdict, --workers and the stop flags
conversion_record/  the conversion record in run.json: written around convert's run, checked before a collection and
                    before a corpus join; sidecar, script and connector key-code digests
```

`tests/unit/forge_runner/test_boundaries.py` holds each entry's interface and which imports which.

## Rules

- `jvm/_processes.py` is the one module that kills a process by its PID. A unit test's fake process has a made-up PID, so `tests/tree_kill_guard.py` replaces that kill for every unit test, and `tests/unit/conftest.py` replaces it at every name of a package listed in its `OWN_PACKAGES`. A new package is listed there before any test runs; a second direct kill fails `tests/unit/test_process_kill_sources.py`.
- Every worker and one-shot JVM is bound to a Windows job object with kill-on-close, so a hard-killed supervisor takes its JVMs with it.
- The first JVM command a process builds removes the altered-card scripts a killed `collect-altered-cards` left staged in Forge's custom-cards directory; a run that stages some claims the directory first (`claim_staging`).
- Given a `GracefulStop`, `ForgeWorkerPool` runs the match workers' stop protocol (`specs/025-ability-effect-model-gen3/contracts/cli.md` § Match worker stop protocol); without one, as for `draft`'s workers, it kills every worker at the end. With or without, it kills its longest-running worker every status interval, which is containment, not tuning (`src/effects/docs/collection-runs.md` § Short-lived workers).
- `worker_count` is the `--workers` type of every command that starts a worker pool and of the shard readers of `effects rule-counts` and `build-corpus`: 1 to 12, an explicit default of 12, never the CPU count.
- The failure patterns and the status line's members are written by the Java workers: `tests/unit/forge_runner/worker_pool/test_worker_failures.py` holds the patterns to the Java sources.
- One definition serves `convert`, `effects build-corpus` and the collectors: the sidecars' suffix, walk and digest, the scripts' digest, and the connector's key-code digest. `connector_digest` is recorded in every conversion, so its choice of classes cannot change without refusing every tree converted before.
- `collection_conversion` runs before a collecting command starts a worker. A records directory holds one conversion: `record_collection` refuses another, and `require_joinable` refuses one that differs from the tree's in sidecars or connector key code, or a directory naming more than one collection version.
