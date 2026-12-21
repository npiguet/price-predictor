---
name: deep-modules
description: Use when restructuring a large flat folder of Python modules into packages; when asked for "deep modules", information hiding or a package's public interface in the sense of Ousterhout's "A Philosophy of Software Design"; when deciding what a package's `__init__.py` and `__all__` export, which modules to merge or split, or how to keep callers from reaching into a package's internals; when a folder has dozens of modules each imported from outside.
---

# Deep modules in Python packages

A module is **deep** when the knowledge it hides is large and what callers must know to use it is
small (John Ousterhout, *A Philosophy of Software Design*, ch. 4–5). In Python the unit that
matters at folder scale is the **package**: its interface is every name any outside file imports
from it, by any path. A folder of 33 modules that outside code imports one by one is 33 shallow
modules, however it is nested.

**Core rule: a restructuring is done when the measured interface is narrower, not when the files
have moved.** Moving files into subfolders and exporting whatever callers import today only
relocates the leakage into `__init__.py`.

## Procedure

### 1. Measure the interface as it is used

```bash
python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure --no-tests
python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure --by-caller
```

It parses (never imports) `src/`, `scripts/` and `tests/` and prints the interface width (distinct
names used from outside), the outside files reaching in, references to private names, and the
lines hidden. `--no-tests` is the production interface; the difference with the full run is what
tests reach into. Keep both numbers: they are the before/after of the work.

Measure the folder as a whole first, then each new package on its own once it exists: the folder's
width is what the rest of the code base pays, each package's width is what its siblings pay.

### 2. List the knowledge, then draw packages around it

Write down the design decisions the folder holds: file formats and their grammar, wire protocols,
checkpoint keys, path layouts, JVM arguments, magic constants, ordering rules. For each, grep
where it is known. A decision known on both sides of a boundary is **information leakage**: the
modules that share it belong in one package.

A package must pass three tests:
- **One sentence** says what it hides ("how a sealed checkpoint is laid out on disk and named").
  A sentence with "and" between unrelated things means two packages.
- **Its name names the knowledge**, not a kind of code. `readers/`, `stores/`, `helpers/`,
  `utils/`, `cli/` group by kind: each still leaks its format to whoever uses the result.
- **It is not a pipeline step.** `load/`, `parse/`, `write/` (temporal decomposition) splits one
  format's knowledge across three packages. A file format's reader and writer go together.

**Module or package:** a unit whose implementation fits one file of ≲ 300 LoC stays a module
(`scorer_examples.py`) with private `_helpers`; it becomes a package only when what it hides needs
several files.

**Entry points are the exception to the kind rule.** The command-line modules (`cli.py`, `cli_*.py`)
are the composition root: nothing imports them but `__main__` and their tests. Grouping them in
one package is fine when its interface is `main(argv=None)` (plus `build_parser` if help-text tests
need it) and tests drive commands through `main([...])`, not through `run_*` or `_parse_*`.

### 3. Design each interface before moving code

Write the package's `__init__.py` first: a docstring stating what it hides, then `__all__`. Then
make it **smaller than the production width measured in step 1**:

| Technique | Shape of the change |
|---|---|
| Pull complexity down | The package reads its own defaults, paths and config; callers stop passing them |
| Merge conjoined calls | Callers always call `a()` then `b()` → one function |
| General over special | Four `check_x_error(args)` → one `errors(args)` or a validated `Settings.from_args(args)` |
| Define errors out of existence | Validation inside the constructor; no separate "check" API |
| Drop pass-throughs | No re-export of another package's names (`BASIC_LAND_NAMES` belongs to its owner) |
| Hide the format | Callers get domain objects, never raw rows, keys or line grammar |

Export a name only when a production caller outside the package needs it after these changes. The
interface the callers use today is the starting measurement, never the target.

Changing callers is part of the job (the user, 2026-12-21): in `src/`, `scripts/` and `tests/`, in
any package, rewrite them onto the smaller or more general interface whenever that reasonably
narrows it. The work of rewriting callers is never a reason to keep a name public.

A value type with no I/O knowledge (a dataclass of domain fields) that several packages pass around
belongs in the layer's `domain` package; moving it there narrows the interface legitimately. A
re-export of it from infrastructure does not.

Example of the shape (illustrative): a flag module that exports `add_cap_flags`,
`add_directed_fork_flags`, `caps_from_args`, `positive_int`, `candidate_rate_error`,
`directed_fork_error`, … (20 names, each CLI calling six of them in the same order) becomes
`add_collection_flags(parser)` and `CollectionSettings.from_args(args)`, which raises one
`ValueError` naming the bad flag. Two names; the flags, their ranges and their checks are hidden.

### 4. Merge shallow modules, inside the CodeScene limits

Inside a package, fold a module that holds one helper for one user into that user, and two modules
that share a format or are always edited together into one. Keep the opposite in mind: a deep
package is **several private files behind one small interface**, not one giant file. Every file
still scores 10.0 under the **codescene-refactoring** skill (functions small, files ≲ 300 LoC);
small private functions are fine, small *public* ones are the smell. A module that already exceeds
~300 LoC when it moves is split by the knowledge it holds into private modules, in its own commit
after the move.

### 5. Python mechanics

- Layout: `pkg/__init__.py` (docstring, re-exports, `__all__`) and private modules `pkg/_store.py`,
  `pkg/_format.py`. Outside code imports only `from pkg import Name`.
- Inside the package, modules import siblings directly (`from pkg._format import parse_line`),
  never through `pkg/__init__.py`: that creates import cycles.
- `import pkg` runs `__init__.py` and so imports every module it re-exports. A torch-free consumer
  (the `build-corpus` survey workers, `tests/unit/effects/test_import_boundaries.py`'s
  fresh-interpreter checks) must not get torch through a re-export: keep the heavy part in its own
  package, or load it lazily with a module `__getattr__` (PEP 562).
- **A class pickled into an artefact has a frozen module path.** `torch.load(...,
  weights_only=False)` and `pickle.load` resolve classes by `module.QualName`: this repo has them in
  `draft/infrastructure/draft_agent_store.py`, `effects/infrastructure/effect_model_store.py` and
  the control-score cache in `effects/application/control_workers.py`. Before moving such a class,
  grep what those payloads hold; if a class in them moves, existing checkpoints stop loading, so
  ask the user first.
- `monkeypatch.setattr("pkg._store.subprocess.run", ...)` patches where the name is looked up: the
  target string moves with the code. `interface_report.py` counts those strings.
- Rewrite every caller to the new path. No compatibility re-exports at the old path, no shim
  modules: old paths stop existing.

### 6. Tests go through the interface

A package's tests import `from pkg import ...` like any caller. A test that needs a private name
shows that the interface lacks something, or that the test pins an implementation choice: fix the
interface or test the behaviour. The one place a private import is allowed is the package's own
test folder, for an algorithm whose cases cannot be reached through the interface at a sane cost;
say so in that test's docstring.

### 7. Make the boundary a test

Add an AST boundary test modelled on `tests/unit/effects/test_import_boundaries.py` (parses the
source, no new dependency, no torch import). It asserts:
1. no file outside `pkg` (apart from its own test folder) imports `pkg._anything` or names it in a
   string;
2. every name imported from `pkg` is in `pkg.__all__`;
3. packages import each other only along the directions declared in the plan.

Package-level directions (`sealed` ← `draft`/`effects`, never the reverse) are asserted as they
stand. Measure the layer directions inside the package (`domain`/`application`/`infrastructure`)
before asserting them: where today's code already breaks a rule a `CLAUDE.md` states, report it to
the user instead of either enforcing it silently or dropping it.

An existing boundary test is a caller: rewrite `tests/unit/effects/test_import_boundaries.py`'s
allow-list to the new paths and the narrowed names in the same commit as the move.

Plant one violation and watch the test fail before trusting it.

### 8. Execute and verify

- One package per commit: `git mv` first so history follows, then the interface changes and
  caller rewrites, then its tests.
- Before/after: `interface_report.py` (production width and reaching files down), `cs review` on
  every touched file (10.0), `ruff check`, the tests covering the callers.
- `grep` the old dotted paths over `src scripts tests`, `*.md` (`CLAUDE.md`, `src/*/docs/`,
  `GLOSSARY.md`) and string constants: nothing left. Update docs through **maintaining-claude-md**.
- CLI help text and every output file a moved command writes: byte-identical before and after.

## Red flags (Ousterhout's list, as they show in this repo)

| Flag | What it looks like |
|---|---|
| Shallow module | A package that other code imports exports 10+ names; a module whose functions are one-liners around another module's |
| Information leakage | The same key names, field order or path pattern written in two packages |
| Temporal decomposition | Packages named after steps: `read_*`, `parse_*`, `write_*` of one format apart |
| Overexposure | Callers must pass options most of them never change |
| Pass-through | A function that only forwards its arguments to another package |
| Conjoined methods | Two public functions always called in sequence |
| Hard to name / describe | The package's one-sentence description needs "and" or "misc" |
| Interface = today's usage | `__all__` was produced by listing what callers import now |

## Common mistakes

- Declaring success on a folder tree while the production interface width is unchanged.
- Making every module private by renaming (`_x.py`) without shrinking the interface: same width,
  more churn.
- Grouping by kind (`stores/`, `readers/`, `cli/`) or by pipeline step.
- Letting tests in other packages import private modules, or leaving monkeypatch strings pointing
  at old paths (they fail only when that test runs).
- Moving a class that a pickled checkpoint references.
- A giant merged file that fails CodeScene's file-size or function-count smells.
