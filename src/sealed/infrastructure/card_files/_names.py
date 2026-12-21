"""How a card name becomes its converted file's name and directory.

The name sanitising, the rebalanced-card spelling and directory, the
letter-keyed tree layout, and the table of filename corrections below.

The corrections:

Forge card scripts occasionally contain typos or non-standard naming
that differs from the canonical card name used in match outcomes.
This table maps the *sanitized* correct name to the *sanitized*
on-disk stem so the embedding loader can find the file.

Format:  correct_sanitized_name → actual_filename_stem
         or  correct_sanitized_name → letter_dir/actual_filename_stem
         (use dir/ prefix when the first-letter directory differs)
"""

from price_predictor.infrastructure.card_filenames import sanitize_card_name

FILENAME_CORRECTIONS: dict[str, str] = {
    "fanatical_strength": "fanatical_strenght",
    "mintstrosity": "minstrosity",
    "fear_of_surveillance": "fear_of_surveilance",
    "winter_cursed_rider": "winter_cursed_raider",
    "2_mace": "p/+2_mace",
    "summon_chocomog": "summon_choco_mog",
    "streetwise_negotiator": "streetwise_negotiatior",
    # Forge's filename for "Village Watch // Village Reavers" has a stray
    # "er": "village_watcher_village_reavers.txt" (the name: line is correct).
    "village_watch": "village_watcher_village_reavers",
    "summon_gf_cerberus": "summon_g_f_cerberus",
    "fallaji_archaeologist": "fallaji_archeologist",
    "pathfinding_axejaw": "pathfinding_exejaw",
    "summon_gf_ifrit": "summon_g_f_ifrit",
    "vhal_candlekeep_researcher": "vhal_candelkeep_researcher",
    "voldaren_thrillseeker": "voldaren_thrilseeker",
    "sita_varma_masked_racer": "sita_varma_masker_racer",
    "spdr_piloted_by_peni": "sp_dr_piloted_by_peni",
    "duke_ulder_ravengard": "duke_ulder_ravenguard",
    # Forge's filename for "Bespoke Bō" has a stray space: "bespoke _bo.txt".
    "bespoke_bo": "bespoke _bo",
}


_REBALANCED_DIR = "rebalanced"


def split_filename(card_name: str) -> tuple[str, str]:
    """The card's sanitized filename stem and the directory it sits in under
    the tree's root: its first letter.

    Alchemy/Arena rebalanced cards are named "A-Akki Ronin" and live under
    cardsfolder/rebalanced/ as "a-akki_ronin.txt": the literal "a-" prefix is
    kept (the general sanitizer would turn it into "a_"), and the directory is
    "rebalanced" rather than first-letter.
    """
    if card_name[:2].upper() == "A-" and len(card_name) > 2:
        stem = sanitize_card_name(card_name[2:], FILENAME_CORRECTIONS)
        return f"a-{stem}", _REBALANCED_DIR
    resolved = sanitize_card_name(card_name, FILENAME_CORRECTIONS)
    if "/" in resolved:
        first_letter, filename = resolved.split("/", 1)
        return filename, first_letter
    return resolved, resolved[0] if resolved else "_"
