"""The packages of ``sealed.infrastructure`` and what each shows the rest of
the code.

Each package hides one piece of knowledge behind the names its ``__all__``
lists. This file keeps it that way by parsing the source tree (no import of
the code under test, so no torch): code outside a package imports only those
names, from the package itself and never from one of its private modules;
a string naming a package's attribute, as a ``monkeypatch`` target does, names
one of them too; the packages import each other only along the directions
declared here; and the packages a torch-free process imports load no torch.
A package's own test folder, ``tests/unit/sealed/infrastructure/<package>/``,
is the one place that may reach its private modules.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.unit.effects.file_builders import fresh_interpreter_env

_ROOT = Path(__file__).resolve().parents[3]
_FOLDER = _ROOT / "src" / "sealed" / "infrastructure"
_PREFIX = "sealed.infrastructure"

#: Each package's interface. Widening one is a decision: it is made here.
_INTERFACES: dict[str, set[str]] = {
    "card_files": {"CardEmbeddingTable", "ConvertedCards"},
    "checkpoints": {
        "PickerCheckpoint", "PickerRunFiles", "PickerSnapshot",
        "ScorerCheckpoint", "ScorerRunFiles", "ScorerSnapshot",
        "load_card_encoder",
        "load_picker", "load_picker_checkpoint", "load_scorer", "load_scorer_checkpoint",
        "save_sealed_encoder",
    },
    "collection_flags": {"add_collection_flags", "collection_caps", "directed_fork_needs"},
    "command_line": {"build_parser", "main"},
    "corpus_files": {
        "GeneratedDecksWriter", "deck_label", "iter_cards_played", "iter_match_outcomes",
        "read_generated_decks", "read_pools",
    },
    "forge_workers": {
        "MatchWorkerConnector", "PlaytestConnector", "WorkerDecks", "WorkerLaunch",
        "WorkerRecords", "WorkerStopProtocol", "dropped_events_report",
    },
    "resume": {
        "ResumableFlags", "ResumeRefused", "Resumed", "recorded_config", "resumed_input_paths",
    },
    "scorer_examples": {
        "EmbeddingTable", "MatchTrainingExample", "TrainingBatch",
        "build_training_examples", "example_loader",
    },
}

#: The sibling packages each package may import. ``command_line`` is the
#: composition root and the only one that may import ``sealed.application``;
#: every other package imports ``sealed.domain`` and ``price_predictor`` only.
_MAY_IMPORT: dict[str, set[str]] = {
    "card_files": set(),
    "checkpoints": set(),
    "collection_flags": set(),
    "command_line": set(_INTERFACES) - {"command_line"},
    "corpus_files": set(),
    "forge_workers": set(),
    "resume": set(),
    "scorer_examples": {"card_files", "corpus_files"},
}

#: The packages that load no torch: a process that only reads a corpus file,
#: parses the collection flags or starts a worker imports them alone.
_TORCH_FREE = ("card_files", "collection_flags", "corpus_files", "forge_workers", "resume")

_ATTRIBUTE_IN_STRING = re.compile(rf"{re.escape(_PREFIX)}\.(\w+)\.(\w+)")


def _package_files(package: str) -> list[Path]:
    module = _FOLDER / f"{package}.py"
    if module.is_file():
        return [module]
    return sorted(p for p in (_FOLDER / package).rglob("*.py") if "__pycache__" not in p.parts)


def _declared_interface(package: str) -> set[str]:
    """The package's ``__all__``, read from its source."""
    source = _package_files(package)[0] if (_FOLDER / f"{package}.py").is_file() else (
        _FOLDER / package / "__init__.py"
    )
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "__all__":
            return set(ast.literal_eval(node.value))
    return set()


def _owner(path: Path) -> str | None:
    """The package ``path`` belongs to: one of its source files, or a file of
    its own test folder."""
    for package in _INTERFACES:
        own_tests = _ROOT / "tests" / "unit" / "sealed" / "infrastructure" / package
        if path in _package_files(package) or own_tests in path.parents:
            return package
    return None


def _files_naming_the_folder() -> Iterator[tuple[Path, ast.Module]]:
    """Every source, script and test file that names ``sealed.infrastructure``, parsed."""
    for top in ("src", "scripts", "tests"):
        for path in sorted((_ROOT / top).rglob("*.py")):
            if "__pycache__" in path.parts or path == Path(__file__).resolve():
                continue
            text = path.read_text(encoding="utf-8")
            if _PREFIX in text:
                yield path, ast.parse(text, filename=str(path))


def _absolute_from_import(node: ast.ImportFrom) -> list[tuple[str, tuple[str, ...]]]:
    if node.level or node.module is None:
        return []
    return [(node.module, tuple(alias.name for alias in node.names))]


def _imports_of(node: ast.AST) -> list[tuple[str, tuple[str, ...]]]:
    """The absolute imports one syntax node makes, as ``(module, names)``:
    ``names`` is empty for a plain ``import x.y``."""
    if isinstance(node, ast.Import):
        return [(alias.name, ()) for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        return _absolute_from_import(node)
    return []


def _in_folder(module: str) -> bool:
    return module == _PREFIX or module.startswith(_PREFIX + ".")


def _folder_imports(tree: ast.Module) -> list[tuple[str, tuple[str, ...], int]]:
    """The tree's imports from the folder, as ``(module, names, line)``."""
    return [
        (module, names, node.lineno)
        for node in ast.walk(tree)
        for module, names in _imports_of(node)
        if _in_folder(module)
    ]


def _import_violation(module: str, names: tuple[str, ...], owner: str | None) -> str | None:
    """Why an import from the folder reaches past an interface, or None."""
    package, _, inside = module.removeprefix(_PREFIX).lstrip(".").partition(".")
    if package == owner:
        return None
    if package not in _INTERFACES:
        return f"imports {module}: name the package, as `from {_PREFIX}.<package> import ...`"
    if inside:
        return f"imports {module}, a module inside the package {package}"
    undeclared = sorted(set(names) - _INTERFACES[package])
    if undeclared or not names:
        return f"imports {undeclared or 'the whole module'} from {package}, outside its __all__"
    return None


def _strings(tree: ast.Module) -> list[tuple[str, int]]:
    """Every string constant of the tree, with its line."""
    constants = (node for node in ast.walk(tree) if isinstance(node, ast.Constant))
    return [(node.value, node.lineno) for node in constants if isinstance(node.value, str)]


def _outside_the_interface(package: str, name: str, owner: str | None) -> bool:
    """Whether ``package.name``, named by a file of ``owner``, is hidden from it."""
    if package == owner or package not in _INTERFACES:
        return False
    return name not in _INTERFACES[package]


def _string_violations(tree: ast.Module, owner: str | None) -> list[str]:
    """The strings naming an attribute of a package that is not in its interface."""
    return [
        f"line {lineno} names {_PREFIX}.{package}.{name} in a string"
        for text, lineno in _strings(tree)
        for package, name in _ATTRIBUTE_IN_STRING.findall(text)
        if _outside_the_interface(package, name, owner)
    ]


def test_the_folder_holds_only_the_declared_packages():
    found = {
        path.stem for path in _FOLDER.iterdir()
        if path.name not in ("__init__.py", "__pycache__")
    }
    assert found == set(_INTERFACES)
    init = ast.parse((_FOLDER / "__init__.py").read_text(encoding="utf-8"))
    assert all(isinstance(node, ast.Expr) for node in init.body), (
        "sealed/infrastructure/__init__.py re-exports nothing: a torch-free "
        "importer of one package must not load the others"
    )


@pytest.mark.parametrize("package", sorted(_INTERFACES))
def test_each_package_declares_the_interface_listed_here(package):
    assert _declared_interface(package) == _INTERFACES[package]


def test_code_outside_a_package_uses_only_its_interface():
    violations = []
    for path, tree in _files_naming_the_folder():
        owner = _owner(path)
        where = path.relative_to(_ROOT).as_posix()
        for module, names, lineno in _folder_imports(tree):
            problem = _import_violation(module, names, owner)
            if problem is not None:
                violations.append(f"{where}:{lineno} {problem}")
        violations.extend(f"{where}: {problem}" for problem in _string_violations(tree, owner))
    assert not violations, "\n  ".join(["reaching past a package's interface:", *violations])


#: This repository's packages above ``price_predictor``, and its scripts.
_OWN_CODE = ("sealed", "draft", "effects", "scripts")


def _own_code_imports(path: Path) -> list[tuple[str, int]]:
    """The file's imports of this repository's code above ``price_predictor``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        (module, node.lineno)
        for node in ast.walk(tree)
        for module, _names in _imports_of(node)
        if module.split(".")[0] in _OWN_CODE
    ]


def _direction_violation(package: str, module: str) -> bool:
    """Whether ``package`` importing ``module`` goes against the declared directions."""
    if package == "command_line":
        return not module.startswith("sealed.")
    if module == "sealed.domain" or module.startswith("sealed.domain."):
        return False
    sibling = module.removeprefix(_PREFIX + ".").split(".")[0]
    return not (module.startswith(_PREFIX + ".") and sibling in {package, *_MAY_IMPORT[package]})


@pytest.mark.parametrize("package", sorted(_INTERFACES))
def test_a_package_imports_only_along_the_declared_directions(package):
    violations = [
        f"{path.relative_to(_ROOT).as_posix()}:{lineno} imports {module}"
        for path in _package_files(package)
        for module, lineno in _own_code_imports(path)
        if _direction_violation(package, module)
    ]
    assert not violations, "\n  ".join([f"{package} may not import:", *violations])


@pytest.mark.parametrize("package", _TORCH_FREE)
def test_a_torch_free_package_loads_no_torch(package):
    """In a fresh interpreter: a module torch was already imported into would
    hide a package that imports it."""
    probe = (
        f"import sys, {_PREFIX}.{package}; "
        "sys.exit('torch was loaded' if 'torch' in sys.modules else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], env=fresh_interpreter_env(),
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
