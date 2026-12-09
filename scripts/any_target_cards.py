"""Write the any-target coverage round's card list (FR-038).

    python scripts/any_target_cards.py --forge-cards-path ../forge/forge-gui/res/cardsfolder \\
        --cards-folder output/effects/gen3/converted/cardsfolder \\
        --output output/effects/gen3/inputs/<date>-any-target-cards/any-target-cards.txt

Every card whose Forge script holds an activated damage ability that targets any
target (an ``A:AB$ DealDamage`` line with ``ValidTgts$ Any``), one folded card
name per line, sorted: the ``--wording-cards`` file of ``collect-coverage``'s
any-target round. A card is named as the converted tree names it (its file's
first face), and only a card with converted text is written, since the round
decks from converted cards; the scripts left out for that are printed. A card
an excluded card (one no sealed pool deals, or whose script makes cards:
``effects.domain.card_printings``, read from ``--forge-editions-path`` and
``--forge-cards-path``) is left out, and counted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from effects.domain import default_paths
from effects.domain.card_names import fold_card_name
from effects.infrastructure.card_editions import read_excluded_cards
from effects.infrastructure.card_sources import load_converted_cards
from price_predictor.infrastructure.run_manifest import ScriptRun, run_script


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--forge-cards-path", type=Path, required=True,
                        help="Forge's card scripts (forge-gui/res/cardsfolder)")
    parser.add_argument("--cards-folder", type=Path, required=True,
                        help="The generation's converted card tree")
    parser.add_argument("--forge-editions-path", type=Path,
                        default=Path(default_paths.DEFAULT_FORGE_EDITIONS_PATH),
                        help="Forge's editions: a card no sealed pool deals is left out "
                        f"(default: {default_paths.DEFAULT_FORGE_EDITIONS_PATH})")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _is_any_target_damage(line: str) -> bool:
    """An activated ``DealDamage`` line whose targets are ``Any``."""
    if not line.startswith("A:AB$ DealDamage"):
        return False
    params = (part.strip() for part in line.split("|"))
    return any(param.split("$", 1)[0].strip() == "ValidTgts"
               and param.split("$", 1)[1].strip() == "Any"
               for param in params if "$" in param)


def any_target_card(script: Path) -> str | None:
    """The card's first-face name, folded, when any face holds such a line."""
    name = None
    holds = False
    for raw in script.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if name is None and line.startswith("Name:"):
            name = line[len("Name:"):].strip()
        holds = holds or _is_any_target_damage(line)
    return fold_card_name(name) if holds and name else None


def main(argv: list[str] | None = None) -> int | None:
    args = build_parser().parse_args(argv)
    return run_script(args.output.parent, lambda: _run(args), ScriptRun(
        script=__file__, argv=argv,
        inputs=[args.forge_cards_path, args.cards_folder, args.forge_editions_path]))


def _run(args: argparse.Namespace) -> int:
    excluded = read_excluded_cards(args.forge_editions_path, args.forge_cards_path)
    targeting = {name for script in sorted(args.forge_cards_path.rglob("*.txt"))
                 if (name := any_target_card(script))}
    found = {name for name in targeting if not excluded.excludes(name)}
    converted = load_converted_cards(args.cards_folder).keys()
    kept, missing = sorted(found & converted), sorted(found - converted)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(f"{name}\n" for name in kept), encoding="utf-8")
    print(f"{len(targeting)} cards with an activated any-target DealDamage line, "
          f"{len(targeting) - len(found)} of them no sealed pool deals left out; "
          f"{len(kept)} with converted text written to {args.output}")
    for name in missing:
        print(f"no converted text, left out: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
