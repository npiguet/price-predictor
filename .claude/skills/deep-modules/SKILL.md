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

**Core rule: a restructuring is done when callers know less, not when the files have moved.** The
measured interface width is the first check; the knowledge each exported name still hands out is
the second (step 3b). Moving files into subfolders and exporting whatever callers import today only
relocates the leakage into `__init__.py`.

**The layout is a map for agents** (the user, 2026-12-22). An agent that lists the folders should
learn where each functionality is and what it does without opening the code. So a layout has two
goals: callers know less, and the directory names carry business meaning (step 2). Neither
replaces the other: well-named folders over a wide interface are not deep, and a narrow package
named after a mechanism leaves the agent digging.

**Hard rule: every file stays at CodeScene 10.0** (the user, 2026-12-22). Every file a pass
creates, moves or edits, callers and tests included, scores 10.0 under `cs review` before its
commit, following the **codescene-refactoring** skill. A move or redesign that leaves a file below
10.0 is not finished.

## How a pass runs with the user

Settled over the passes on `sealed` and `price_predictor`; start here instead of asking again.

1. **Plan:** a planner reads this skill, `patterns.md` and **codescene-refactoring**, and writes
   one plan file: the full proposed tree first, one line of meaning per entry, then interfaces,
   bugs, slow tests and ordered steps.
2. **Review:** an agent that did not write the plan checks it against the code: facts, missed
   callers, every redesigned interface written out at its callers, and the layout by the listing
   test (step 2). Correct the plan.
3. **Approval:** show the user the tree, plus the decisions listed below. No file moves before
   they approve. A later change to the approved tree goes back to them.
4. **Implementation:** one agent at a time on the branch. Then check scores, ruff, tests and the
   measured interface yourself before reporting.

Agent models are the user's choice per pass.

| Ask the user | Decide yourself, and report |
|---|---|
| The tree; a new or renamed top-level package | Which modules merge, private names, class shapes |
| A new or changed command, flag, output field or file format | Internal renames, layer placement, moving tests |
| Work outside the package the pass is about | How a bug is fixed when no user-visible choice is involved |

Always, without asking:
- Callers may change anywhere. No compatibility shims.
- Old checkpoints don't constrain a design (the user, 2026-12-22): "old checkpoints can be loaded
  by old revisions of the code". Move the classes they hold, change the payload when that hides
  more, and don't spend steps proving old files load. A checkpoint the new code writes must load
  and resume in the new code.
- A bug found is fixed in its own commit, with a test that fails before and passes after.
- Slow or heavy tests covering the touched code are fixed first, in their own commits, still
  proving what they proved. Run a step's test files together in one pytest process, only those
  covering the step, never the full suite.
- The tests that scan all of `src/` cover every step, whatever it touches: end each one with
  `tests/unit/test_no_real_process_kill.py`, `test_process_kill_sources.py` and
  `test_package_order.py` (about 2 s). A step that lists only its own files misses them.
- The registry is updated at the end of the pass, rejected designs included.
- Commit freely; push only when told.

Report with a table of names before and after, the final tree, and what someone running the
commands will notice.

## Procedure

### 1. Measure the interface as it is used

```bash
python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure --no-tests
python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure --by-caller
python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure/checkpoints --members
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

A package must pass four tests:
- **Its name tells a newcomer what functionality is inside.** Someone who knows the game and the
  pipeline but not the code guesses the content from the name. Use the glossary's term, and the
  same term for the same concept in `domain`, `application` and `infrastructure`.
- **One sentence** says what it hides ("how a sealed checkpoint is laid out on disk and named").
  A sentence with "and" between unrelated things means two packages.
- **Its name names the knowledge**, not a kind of code. `readers/`, `stores/`, `helpers/`,
  `utils/`, `cli/` group by kind: each still leaks its format to whoever uses the result.
- **It is not a pipeline step.** `load/`, `parse/`, `write/` (temporal decomposition) splits one
  format's knowledge across three packages. A file format's reader and writer go together.

**The listing test.** Print the proposed tree without its descriptions and read it as an agent
that must find, say, "where is a Forge JVM started?". The layout fails, and is redrawn before
anyone sees it, when:
- one listing mixes subjects (`append_only.py` beside `prediction_service.py`), so that only the
  documentation says which entry belongs to what;
- the parent's name is wrong for the content (a card format under a price predictor): shared
  code piles up in the base package because everyone may import it. Propose the right home, a new
  top-level package included, in the first plan, with its cost beside the alternatives';
- an entry is named after a mechanism, or needs its docstring to be understood.

**A flat folder of many narrow modules** (a `domain/` of value types and models) hides little more
once grouped, but as a flat list it doesn't say what the system does. Group it by business concept
anyway, when each group is a concept a reader would look for. The groups get a narrow `__all__`
like any package and don't widen the interface; a concept that is one module stays one module, with
no one-file folders for symmetry.

**The docstring is the next line of the map:** a package's `__init__.py` opens with one plain
sentence saying what the functionality is for in the game or the pipeline, then what it hides. The
module's `CLAUDE.md` keeps a tree with one line per package.

**Module or package:** a unit whose implementation fits one file of ≲ 300 LoC stays a module
(`scorer_training_examples.py`) with private `_helpers`; it becomes a package only when what it hides needs
several files.

**Entry points are the exception to the kind rule.** The command-line modules (`cli.py`, `cli_*.py`)
are the composition root: nothing imports them but `__main__` and their tests. Grouping them in
one package is fine when its interface is `main(argv=None)` plus `build_parser`. Tests reach a
command's behaviour through `build_parser().parse_args(argv).func(args)` (a small
`handler(command)` test helper), and `main([...])` only where the run manifest or the exit path is
the subject; no test imports a `run_*` or `_parse_*`. A command's private subpackage exposes to its
parent only what the parent calls (`add_parser`); a runner reached through `set_defaults(func=...)`
is not part of it.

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

Before promising "type X carries Y", look for what pins X: a Java twin, a manifest document, a
test asserting its fields one to one. A pinned type keeps its shape, and the plan keeps Y as its
own public name instead.

A value type with no I/O knowledge (a dataclass of domain fields) that several packages pass around
belongs in the layer's `domain` package; moving it there narrows the interface legitimately. A
re-export of it from infrastructure does not.

Example of the shape (illustrative): a flag module that exports `add_cap_flags`,
`add_directed_fork_flags`, `caps_from_args`, `positive_int`, `candidate_rate_error`,
`directed_fork_error`, … (20 names, each CLI calling six of them in the same order) becomes
`add_collection_flags(parser)` and `CollectionSettings.from_args(args)`, which raises one
`ValueError` naming the bad flag. Two names; the flags, their ranges and their checks are hidden.

### 3b. Review the abstraction level of what stays exported

Counting names is not enough. For every exported class, its public methods, attributes and
constructor parameters are interface too. For each one, read how the production callers use it
(`interface_report.py --by-caller`): which attributes they read, which calls they sequence, what
they assemble or compute themselves. Knowledge a caller holds that belongs to the package is a
leak even when the name count is low: a file format, a path or extension, a wire or property name,
a checkpoint key, a tensor layout, an argparse `Namespace`, a default, a validation, an ordering
rule, a call sequence several callers repeat.

Match each leak against the registry in [patterns.md](patterns.md) (built objects instead of
payloads, typed values converted at the edge, slot objects, writer objects, one-call resolvers,
shared helpers with the variance left outside, ...) and apply the fix shape. Its anti-patterns
list holds the redesigns that hide nothing.

**Deeper means fewer, not more.** A deep module hides more AND exposes less; one without the other
is not done. A redesign that pulls knowledge inside but adds names (count the exported names plus
the public methods and attributes of exported classes) has found the right knowledge and the wrong
shape: look for the general-purpose form that folds the new names back in before committing it.
The usual causes are in [patterns.md](patterns.md) 17–21: one name per model kind where the kinds
share a shape, argument-bag types, per-call arguments that are really fixed for the object's
lifetime, stateless one-method classes, and lists each caller writes twice. Count the surface
with `interface_report.py <package> --members`. Hiding a class name whose members callers still
read does not count as narrowing: shrink the members. The interface after a redesign is no wider than
before it; when it truly cannot be, say why in the plan and get the user's approval.

After each pass, add to `patterns.md` every leak met that it does not list, or a new example of
one it does, with the commit that fixed it, and raise its `Seen` count in the index (a rejected
redesign raises its anti-pattern's count). Read the index by count before step 3: the most
frequent patterns are the first to look for in a new package.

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
  `effects/infrastructure/effect_model_store.py` and the control-score cache in `effects/application/control_workers.py`. Moving such a class makes
  existing files unreadable, which is accepted: name the affected files in the report, no more.
  Better, store plain data instead, so the payload pins no path.
- `monkeypatch.setattr("pkg._store.subprocess.run", ...)` patches where the name is looked up: the
  target string moves with the code. `interface_report.py` counts those strings.
- Rewrite every caller to the new path. No compatibility re-exports at the old path, no shim
  modules: old paths stop existing.

### 6. Tests go through the interface


A package's tests import `from pkg import ...` like any caller. A test that needs a private name
shows that the interface lacks something, or that the test pins an implementation choice: fix the
interface or test the behaviour. The one place a private import is allowed is the package's own
test folder (`tests/.../<package>/`), for an algorithm whose cases cannot be reached through the
interface at a sane cost; say so in that test's docstring, and let the boundary test encode the
exception.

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

The test also holds one `__all__` table per package, so widening an interface means editing the
test; checks strings (monkeypatch targets) as well as imports; probes the torch-free packages in a
fresh interpreter; and asserts what the folder may contain. Keep its AST helpers small: it must
score 10.0 like any file.

Plant one violation per rule and watch the test fail before trusting it.

### 8. Execute and verify

- Characterise before the first move, from an export of the base commit (`git archive <base>`
  into the scratch dir), with one script run against both trees that tries the new import path
  first, then the old: readers and writers, store payload keys, connector command lines (JVM
  `-D` order included), `--help` of every command, and every refusal. Include one case per pair
  of checks that can fail together: folding checks into one function changes which error wins.
- State the check order in the plan for any constructor-like function that validates; a check that
  queries a JVM is stubbed at its owning module (`forge_runner.jvm`),
  and every test that builds the object needs the stub.
- One package per commit: `git mv` first so history follows, then the interface changes and
  caller rewrites, then its tests. Renames stay staged after `git mv`: check
  `git diff --cached --stat` before each commit, or commit with pathspecs.
- Before/after: `interface_report.py` (production width and reaching files down), `cs review` on
  every touched file (10.0), `ruff check`, the tests covering the callers.
- `grep` the old dotted paths and the names of deleted functions over `src scripts tests`, Java
  comments under `forge-connector/`, `*.md` (`CLAUDE.md`, `src/*/docs/`, `GLOSSARY.md`, specs) and
  string constants: nothing left.
- Look for config fields and parameters only a test still reads once their knowledge moved into a
  package: delete them. Update docs through **maintaining-claude-md**.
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
| Payload interface | Callers rebuild objects, sniff fields or repeat call sequences on what the package returns ([patterns.md](patterns.md)) |
| Twin names | `load_scorer_checkpoint` / `load_picker_checkpoint`, `ScorerRunFiles` / `PickerRunFiles`: one name per kind for one shape |
| Argument-bag export | An exported type that callers fill once inline and never read |
| One-method class | Callers build a stateless object only to call one method on it |
| Interface grew | The redesign hid knowledge but the exported surface got wider |

## Common mistakes

- Declaring success on a folder tree while the production interface width is unchanged.
- Making every module private by renaming (`_x.py`) without shrinking the interface: same width,
  more churn.
- Grouping by kind (`stores/`, `readers/`, `cli/`) or by pipeline step.
- Letting tests in other packages import private modules, or leaving monkeypatch strings pointing
  at old paths (they fail only when that test runs).
- Keeping a class in the wrong place because an old checkpoint names it.
- A giant merged file that fails CodeScene's file-size or function-count smells.
