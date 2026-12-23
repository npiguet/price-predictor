"""What the boundary tests share: how a folder of packages is parsed and held to
the interfaces a test declares for it.

The source tree is parsed, never imported, so a boundary test loads no torch.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class BoundedFolder:
    """A folder of packages and the interface each one shows the rest of the code.

    ``prefix`` is the folder's dotted name (``sealed.domain``), ``interfaces``
    each entry's declared ``__all__``. An entry is a package or a single
    module. The test folder named like the entry,
    ``tests/unit/<prefix as a path>/<entry>/``, is the one place outside it
    that may reach its private modules. ``whole_modules`` are the
    entries another file may import as a module, ``from <prefix> import <entry>``.
    ``may_reach_inside`` names, per entry, the files outside its test folder
    that may use its private modules, each as a path from the repository root.
    ``subfolders`` are the entries that hold entries of their own, which another
    ``BoundedFolder`` declares. ``shared`` are the modules only the folder's own
    files, and its test folder's, may import.
    """

    prefix: str
    interfaces: Mapping[str, set[str]]
    whole_modules: frozenset[str] = frozenset()
    may_reach_inside: Mapping[str, frozenset[str]] = field(default_factory=dict)
    subfolders: frozenset[str] = frozenset()
    shared: frozenset[str] = frozenset()

    @property
    def folder(self) -> Path:
        return ROOT / "src" / Path(*self.prefix.split("."))

    def entries(self) -> set[str]:
        """The packages and modules the folder holds, by name."""
        return {
            path.stem for path in self.folder.iterdir()
            if path.name not in ("__init__.py", "__pycache__") and path.suffix in ("", ".py")
        }

    def all_files(self) -> list[Path]:
        return python_files(self.folder)

    def package_files(self, package: str) -> list[Path]:
        module = self.folder / f"{package}.py"
        if module.is_file():
            return [module]
        return python_files(self.folder / package)

    def declared_interface(self, package: str) -> set[str]:
        """The package's ``__all__``, read from its source."""
        module = self.folder / f"{package}.py"
        source = module if module.is_file() else self.folder / package / "__init__.py"
        for node in parsed(source).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "__all__":
                return set(ast.literal_eval(node.value))
        return set()

    def reexports_nothing(self) -> bool:
        """Whether the folder's own ``__init__.py`` is a docstring only."""
        body = parsed(self.folder / "__init__.py").body
        return all(isinstance(node, ast.Expr) for node in body)

    def interface_violations(self) -> list[str]:
        """Every place outside a package that reaches past its interface: an
        import, or a string naming an attribute as a ``monkeypatch`` target does."""
        violations = []
        for path, tree in self._files_naming_the_folder():
            where = path.relative_to(ROOT).as_posix()
            owned = self._owned_by(path, where)
            for module, names, lineno in imports_of(tree):
                problem = self._import_violation(module, names, owned)
                if problem is not None:
                    violations.append(f"{where}:{lineno} {problem}")
            violations.extend(
                f"{where}: {problem}" for problem in self._string_violations(tree, owned)
            )
        return violations

    def _files_naming_the_folder(self) -> Iterator[tuple[Path, ast.Module]]:
        """Every source, script and test file that names the folder, parsed."""
        paths = [path for top in ("src", "scripts", "tests") for path in python_files(ROOT / top)]
        for path, source in zip(paths, sources(paths)):
            if self.prefix in source:
                yield path, parsed(path)

    def _owned_by(self, path: Path, where: str) -> set[str]:
        """The entries whose private modules ``path`` may use."""
        invited = {entry for entry, files in self.may_reach_inside.items() if where in files}
        shared = self.shared if self._own_folder(path) is not None else set()
        return invited | self.subfolders | shared | ({self._owner(path)} - {None})

    def _owner(self, path: Path) -> str | None:
        """The package ``path`` belongs to: one of its source files, or a file
        of its own test folder."""
        folder = self._own_folder(path)
        if folder is None:
            return None
        entry = path.relative_to(folder).parts[0].removesuffix(".py")
        return entry if entry in self.interfaces else None

    def _own_folder(self, path: Path) -> Path | None:
        """The folder itself or its test folder, whichever holds ``path``."""
        own_tests = ROOT / "tests" / "unit" / Path(*self.prefix.split("."))
        return next((f for f in (self.folder, own_tests) if f in path.parents), None)

    def _import_violation(
        self, module: str, names: tuple[str, ...], owned: set[str],
    ) -> str | None:
        """Why an import from the folder reaches past an interface, or None."""
        if module == self.prefix:
            return self._whole_module_violation(names)
        if not module.startswith(self.prefix + "."):
            return None
        package, _, inside = module.removeprefix(self.prefix + ".").partition(".")
        if package in owned:
            return None
        if package not in self.interfaces:
            return f"imports {module}, which declares no interface"
        if inside:
            return f"imports {module}, a module inside the package {package}"
        undeclared = sorted(set(names) - self.interfaces[package])
        if undeclared or not names:
            return f"imports {undeclared or 'the whole module'} from {package}, outside its __all__"
        return None

    def _whole_module_violation(self, names: tuple[str, ...]) -> str | None:
        """Why an import from the folder itself, naming whole entries, is refused, or None."""
        if names and self.whole_modules.issuperset(names):
            return None
        return (
            f"imports {', '.join(names) or 'the folder'} from {self.prefix}: name the "
            f"package, as `from {self.prefix}.<package> import ...`"
        )

    def _string_violations(self, tree: ast.Module, owned: set[str]) -> list[str]:
        """The strings naming an attribute of a package that is not in its interface."""
        attribute = re.compile(rf"{re.escape(self.prefix)}\.(\w+)\.(\w+)")
        return [
            f"line {lineno} names {self.prefix}.{package}.{name} in a string"
            for text, lineno in _strings(tree)
            for package, name in attribute.findall(text)
            if self._hidden(package, name, owned)
        ]

    def _hidden(self, package: str, name: str, owned: set[str]) -> bool:
        """Whether ``package.name``, named by a file that may use the
        private modules of ``owned``, is hidden from it."""
        if package in owned or package not in self.interfaces:
            return False
        return name not in self.interfaces[package]


@cache
def python_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*.py") if "__pycache__" not in p.parts)


@cache
def _source(path: Path) -> str:
    """The file's text, read once for every test of the process."""
    return path.read_text(encoding="utf-8")


def sources(paths: list[Path]) -> list[str]:
    """The files' texts. Windows takes about 10 ms to open a file it has not
    seen lately, which one at a time is over 10 s for the whole tree."""
    with ThreadPoolExecutor(max_workers=8) as readers:
        return list(readers.map(_source, paths))


def parsed(path: Path) -> ast.Module:
    return ast.parse(_source(path), filename=str(path))


def imports_of(tree: ast.Module) -> list[tuple[str, tuple[str, ...], int]]:
    """The tree's absolute imports, as ``(module, names, line)``: ``names`` is
    empty for a plain ``import x.y``."""
    return [
        (module, names, node.lineno)
        for node in ast.walk(tree)
        for module, names in _node_imports(node)
    ]


def _node_imports(node: ast.AST) -> list[tuple[str, tuple[str, ...]]]:
    if isinstance(node, ast.Import):
        return [(alias.name, ()) for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        return _absolute_from_import(node)
    return []


def _absolute_from_import(node: ast.ImportFrom) -> list[tuple[str, tuple[str, ...]]]:
    if node.level or node.module is None:
        return []
    return [(node.module, tuple(alias.name for alias in node.names))]


def _strings(tree: ast.Module) -> list[tuple[str, int]]:
    """Every string constant of the tree, with its line."""
    constants = (node for node in ast.walk(tree) if isinstance(node, ast.Constant))
    return [(node.value, node.lineno) for node in constants if isinstance(node.value, str)]


def import_violations(paths: list[Path], refused) -> list[str]:
    """The imports of ``paths`` that ``refused(module)`` turns away, as
    ``file:line imports module``."""
    return [
        f"{path.relative_to(ROOT).as_posix()}:{lineno} imports {module}"
        for path in paths
        for module, _names, lineno in imports_of(parsed(path))
        if refused(module)
    ]


def report(heading: str, violations: list[str]) -> str:
    """The message of a failed boundary assertion: one violation per line."""
    return "\n  ".join([heading, *violations])
