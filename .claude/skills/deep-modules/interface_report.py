"""Measure a Python package's interface as its outside callers actually use it.

Usage (from the repo root; any interpreter, stdlib only):

    python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure
    python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure --by-caller
    python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure --no-tests
    python .claude/skills/deep-modules/interface_report.py src/sealed/infrastructure/resume.py
    python .claude/skills/deep-modules/interface_report.py <package> --members

The target is a package folder or a single module file.

The package's dotted name comes from its path under ``src/`` (or ``scripts/``).
Every ``.py`` file under ``src/``, ``scripts/`` and ``tests/`` outside the
package is parsed (never imported) and each reference into the package is
counted:

- ``from pkg.mod import name``                 -> ``mod.name``
- ``import pkg.mod`` / ``from pkg import mod`` -> ``mod.*`` / ``mod``
- a string constant naming ``pkg.mod.name``    -> ``mod.name (string)``
  (monkeypatch targets, lazy imports)

The report prints the interface width (distinct names used from outside), the
number of outside files that reach in, how many references hit a private name
or module (``_x``), and the non-blank lines hidden behind it. Run it before a
restructuring and after: the package got deeper when width and reaching files
went down while the hidden lines stayed.

``--members`` prints the exported surface instead: each name in ``__all__``
and, for an exported class, its public methods, attributes and constructor
parameters (``exported_surface.py``). That surface is the interface too.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

ROOTS = ("src", "scripts", "tests")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exported_surface import Surface  # noqa: E402


def dotted_name(package: Path) -> str:
    parts = package.with_suffix("").parts if package.suffix == ".py" else package.parts
    anchors = [index for index, part in enumerate(parts) if part in ("src", "scripts")]
    if not anchors:
        sys.exit(f"{package} is not under src/ or scripts/")
    return ".".join(parts[anchors[-1] + 1:])


def source_root(package: Path) -> Path:
    while package.name not in ("src", "scripts"):
        package = package.parent
    return package


def lines_of_code(package: Path) -> int:
    files = [package] if package.is_file() else package.rglob("*.py")
    texts = (path.read_text(encoding="utf-8") for path in files)
    return sum(1 for text in texts for line in text.splitlines() if line.strip())


class ReferenceFinder:
    """Finds what one parsed file uses of the package named ``prefix``."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.string = re.compile(rf"^{re.escape(prefix)}\.([A-Za-z_][\w.]*)$")

    def inner(self, module: str) -> str | None:
        """``module`` relative to the package, "" for the package itself."""
        if module == self.prefix:
            return ""
        if module.startswith(self.prefix + "."):
            return module[len(self.prefix) + 1:]
        return None

    def from_import(self, node: ast.ImportFrom) -> Iterator[str]:
        inner = self.inner(node.module or "") if node.level == 0 else None
        if inner is None:
            return
        for alias in node.names:
            yield f"{inner}.{alias.name}" if inner else alias.name

    def plain_import(self, node: ast.Import) -> Iterator[str]:
        for alias in node.names:
            inner = self.inner(alias.name)
            if inner:
                yield inner + ".*"

    def string_constant(self, node: ast.Constant) -> Iterator[str]:
        match = self.string.match(node.value) if isinstance(node.value, str) else None
        if match:
            yield match.group(1) + " (string)"

    def references(self, tree: ast.AST) -> Iterator[str]:
        readers = {
            ast.ImportFrom: self.from_import,
            ast.Import: self.plain_import,
            ast.Constant: self.string_constant,
        }
        for node in ast.walk(tree):
            reader = readers.get(type(node))
            if reader is not None:
                yield from reader(node)


def outside_files(package: Path, roots: tuple[str, ...]) -> Iterator[Path]:
    for root in roots:
        for path in Path(root).rglob("*.py"):
            resolved = path.resolve()
            if resolved != package and package not in resolved.parents:
                yield path


def parsed(path: Path) -> ast.AST | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return None


def is_private(reference: str) -> bool:
    name = reference.split(" ")[0]
    return any(part.startswith("_") for part in name.split("."))


class InterfaceUse:
    """Who outside the package refers to which of its names, and how often."""

    def __init__(self) -> None:
        self.callers: dict[str, set[str]] = defaultdict(set)
        self.counts: dict[str, int] = defaultdict(int)

    def add(self, reference: str, caller: Path) -> None:
        self.callers[reference].add(caller.as_posix())
        self.counts[reference] += 1

    def report(self, prefix: str, hidden_lines: int, by_caller: bool) -> None:
        files = set().union(*self.callers.values()) if self.callers else set()
        private = sum(n for reference, n in self.counts.items() if is_private(reference))
        print(f"package {prefix}: {hidden_lines} non-blank lines hidden")
        print(f"interface width: {len(self.counts)} distinct names used from outside")
        print(f"outside files reaching in: {len(files)}; references: "
              f"{sum(self.counts.values())} ({private} to private names or modules)")
        for reference in sorted(self.counts, key=lambda r: (-len(self.callers[r]), r)):
            print(f"  {len(self.callers[reference]):4d} files  "
                  f"{self.counts[reference]:4d} refs  {reference}")
            if by_caller:
                for caller in sorted(self.callers[reference]):
                    print(f"            {caller}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("package", type=Path, help="package folder, e.g. src/sealed/infrastructure")
    parser.add_argument("--by-caller", action="store_true", help="list the outside files per name")
    parser.add_argument("--no-tests", action="store_true", help="count production callers only")
    parser.add_argument("--members", action="store_true",
                        help="print the exported names and the public members of exported classes")
    args = parser.parse_args()

    package = args.package.resolve()
    prefix = dotted_name(package)
    if args.members:
        Surface(source_root(package), prefix).report()
        return
    finder = ReferenceFinder(prefix)
    use = InterfaceUse()
    for path in outside_files(package, ROOTS[:2] if args.no_tests else ROOTS):
        tree = parsed(path)
        for reference in finder.references(tree) if tree else ():
            use.add(reference, path)
    use.report(prefix, lines_of_code(package), args.by_caller)


if __name__ == "__main__":
    main()
