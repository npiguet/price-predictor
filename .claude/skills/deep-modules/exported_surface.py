"""The exported surface of a package or module: names in ``__all__`` and, for
each exported class, its public members.

Used by ``interface_report.py --members``. A class's surface is its public
methods and properties, its public class-level fields (dataclass fields
included), the public attributes ``__init__`` assigns on ``self``, and the
parameters of ``__init__`` (``__call__`` counts as a method). Parsed, never
imported.
"""

from __future__ import annotations

import ast
from pathlib import Path


def source_file(root: Path, dotted: str) -> Path | None:
    """The file defining the module ``dotted`` under ``root`` (``src``)."""
    base = root.joinpath(*dotted.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def exported_names(tree: ast.Module) -> list[str]:
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if any(getattr(target, "id", None) == "__all__" for target in targets):
            return [element.value for element in node.value.elts]
    return []


def _is_public(name: str) -> bool:
    return not name.startswith("_") or name == "__call__"


def _assigned(node: ast.AST) -> list[ast.AST]:
    return node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]


def _self_attribute(target: ast.AST | None) -> str | None:
    if isinstance(target, ast.Attribute) and getattr(target.value, "id", "") == "self":
        return target.attr
    return None


def _self_attributes(init: ast.FunctionDef) -> set[str]:
    names = {_self_attribute(target) for node in ast.walk(init) for target in _assigned(node)}
    return {name for name in names if name and _is_public(name)}


def _parameters(init: ast.FunctionDef) -> list[str]:
    arguments = init.args
    names = [arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs]
    return [name for name in names if name != "self"]


def _function_members(item: ast.FunctionDef) -> list[str]:
    if item.name == "__init__":
        return [f"init({', '.join(_parameters(item))})", *sorted(_self_attributes(item))]
    if not _is_public(item.name):
        return []
    is_property = any(getattr(d, "id", "") == "property" for d in item.decorator_list)
    return [item.name if is_property else item.name + "()"]


def _field_members(item: ast.AnnAssign) -> list[str]:
    name = getattr(item.target, "id", "_")
    return [name] if _is_public(name) else []


def class_members(node: ast.ClassDef) -> list[str]:
    """``name()`` for a method, ``name`` for an attribute, ``init(a, b)`` for the constructor."""
    readers = {ast.FunctionDef: _function_members, ast.AnnAssign: _field_members}
    members: list[str] = []
    for item in node.body:
        reader = readers.get(type(item))
        members.extend(reader(item) if reader else [])
    return members


def _member_count(member: str) -> int:
    """A constructor counts one per parameter; any other member counts one."""
    if not member.startswith("init("):
        return 1
    return member.count(",") + 1 if member != "init()" else 0


def _imports(node: ast.AST, name: str) -> bool:
    """An absolute ``from x import name`` line."""
    if not isinstance(node, ast.ImportFrom) or node.level != 0:
        return False
    return any(alias.name == name for alias in node.names)


class Surface:
    """Finds where each exported name is defined, following the
    ``from pkg._x import name`` lines of the package's ``__init__.py``."""

    def __init__(self, root: Path, dotted: str) -> None:
        self.root = root
        self.dotted = dotted

    def _definition(self, tree: ast.Module, name: str, depth: int = 0) -> ast.AST | None:
        for node in tree.body:
            defines = getattr(node, "name", None) == name
            found = node if defines else self._imported(node, name, depth)
            if found is not None:
                return found
        return None

    def _imported(self, node: ast.AST, name: str, depth: int) -> ast.AST | None:
        if not _imports(node, name) or depth >= 5:
            return None
        path = source_file(self.root, node.module or "")
        if path is None:
            return None
        return self._definition(ast.parse(path.read_text(encoding="utf-8")), name, depth + 1)

    def report(self) -> None:
        path = source_file(self.root, self.dotted)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = exported_names(tree)
        total = 0
        for name in names:
            node = self._definition(tree, name)
            members = class_members(node) if isinstance(node, ast.ClassDef) else []
            total += sum(_member_count(member) for member in members)
            print(f"  {name}: {', '.join(members)}" if members else f"  {name}")
        print(f"exported surface: {len(names)} names, {total} members of exported classes "
              "(constructor parameters counted one each)")
