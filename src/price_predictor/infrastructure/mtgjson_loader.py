"""Load and process MTGJSON AllPrintings and AllPricesToday data."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from cards.domain.printing_data import RECOGNIZED_FORMATS, PrintingData

__all__ = ["build_printing_data_map"]

logger = logging.getLogger(__name__)

# Set codes for Alpha, Beta, and Unlimited — the three original core sets.
# A card whose only tournament-legal printings are in these sets gets is_abu_only=True.
_ABU_SET_CODES = frozenset({"lea", "leb", "2ed"})


def _is_constructed_legal(legalities: dict) -> bool:
    """Return True if the card is Legal or Restricted in at least one constructed format."""
    return any(
        legalities.get(fmt, "") in ("Legal", "Restricted")
        for fmt in RECOGNIZED_FORMATS
    )


def _iter_cardmarket_prices(uuid_data: dict) -> Iterator[float]:
    """Yield the latest-date CardMarket retail price for each finish, when present."""
    retail = uuid_data.get("paper", {}).get("cardmarket", {}).get("retail", {})
    for finish in ("normal", "foil"):
        finish_data = retail.get(finish, {})
        if not finish_data:
            continue
        latest_date = max(finish_data.keys())
        price = finish_data[latest_date]
        if price is not None and price >= 0:
            yield price


def _compute_is_abu_only(
    card_legal_uuids: Sequence[str],
    uuid_meta: dict[str, dict[str, Any]],
) -> bool:
    """Return True iff every tournament-legal printing is in Alpha/Beta/Unlimited."""
    legal_set_codes = {
        uuid_meta[u]["setCode"].lower()
        for u in card_legal_uuids
        if u in uuid_meta
    }
    return bool(legal_set_codes) and legal_set_codes.issubset(_ABU_SET_CODES)


def _set_release_year(set_info: dict | list) -> int:
    """Return the set's release year from its set-level data, 1993 when absent or earlier."""
    if not isinstance(set_info, dict):
        return 1993
    try:
        return max(int(str(set_info.get("releaseDate", ""))[:4]), 1993)
    except (ValueError, TypeError):
        return 1993


def _is_kept_printing(card: dict) -> bool:
    """Return True for a paper-available, English, non-funny, non-online-only printing."""
    return (
        "paper" in card.get("availability", [])
        and not card.get("isFunny", False)
        and not card.get("isOnlineOnly", False)
        and card.get("language", "English") == "English"
    )


def _printing_meta(card: dict, set_code: str, set_release_year: int) -> dict[str, Any]:
    """Return the metadata kept for one printing."""
    raw_legalities = card.get("legalities", {})
    return {
        "rarity": card.get("rarity", ""),
        "setCode": card.get("setCode", set_code),
        "isReserved": card.get("isReserved", False),
        "legalities": raw_legalities,
        "printings": card.get("printings", []),
        "is_constructed_legal": _is_constructed_legal(raw_legalities),
        "setReleaseYear": set_release_year,
    }


def _set_cards(set_info: dict | list) -> list:
    """Return a set's cards, whether the set is a list of cards or a set object."""
    return set_info if isinstance(set_info, list) else set_info.get("cards", [])


def build_name_to_uuids(
    allprintings_path: Path,
) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    """Build a mapping of card name -> list of UUIDs from AllPrintings.json.

    Filters to paper-available, English, non-funny, non-online-only cards.

    Returns:
        (name_to_uuids, uuid_meta) where uuid_meta maps a printing's UUID to
        a dict with keys: rarity, setCode, isReserved, legalities, printings.
    """
    logger.info("Loading AllPrintings.json — building name-to-UUID mapping...")
    mapping: dict[str, list[str]] = {}
    uuid_meta: dict[str, dict[str, Any]] = {}

    with open(allprintings_path, encoding="utf-8") as f:
        data = json.load(f)

    for set_code, set_info in data.get("data", {}).items():
        set_release_year = _set_release_year(set_info)
        for card in filter(_is_kept_printing, _set_cards(set_info)):
            name = card.get("name", "")
            uuid = card.get("uuid", "")
            if name and uuid:
                mapping.setdefault(name, []).append(uuid)
                uuid_meta[uuid] = _printing_meta(card, set_code, set_release_year)

    logger.info("Built name-to-UUID mapping (%d card names)", len(mapping))
    return mapping, uuid_meta


def _cheapest_price(
    prices_data: dict, candidate_uuids: list[str],
) -> tuple[float | None, str | None]:
    """Return the lowest CardMarket price among the candidates and the UUID that has it."""
    best_price: float | None = None
    best_uuid: str | None = None
    for uuid in candidate_uuids:
        for price in _iter_cardmarket_prices(prices_data.get(uuid, {})):
            if best_price is None or price < best_price:
                best_price = price
                best_uuid = uuid
    return best_price, best_uuid


def build_price_map_with_uuids(
    allprices_path: Path,
    name_to_uuids: dict[str, list[str]],
    legal_uuids: set[str] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    """Build price map AND track which UUID produced the cheapest price.

    Args:
        legal_uuids: When provided, only UUIDs in this set are considered for
            price selection. Used to exclude non-constructed-legal printings
            (Collector's Edition, 30th Anniversary, etc.) whose prices do not
            reflect the actual tournament card market.

    Returns:
        (price_map, cheapest_uuid_map) where price_map is name->price
        and cheapest_uuid_map is name->uuid of the cheapest printing.
    """
    logger.info("Loading AllPricesToday.json — building price map...")
    with open(allprices_path, encoding="utf-8") as f:
        data = json.load(f)

    prices_data = data.get("data", {})
    result: dict[str, float] = {}
    cheapest_uuids: dict[str, str] = {}
    multi_printing_count = 0

    for name, uuids in name_to_uuids.items():
        candidate_uuids = [u for u in uuids if legal_uuids is None or u in legal_uuids]
        best_price, best_uuid = _cheapest_price(prices_data, candidate_uuids)
        if best_price is None or best_uuid is None:
            continue
        selected_price = max(best_price, 0.01)
        result[name] = selected_price
        cheapest_uuids[name] = best_uuid
        if len(candidate_uuids) > 1:
            multi_printing_count += 1
            logger.debug(
                "  %s: selected €%.2f from uuid %s",
                name,
                selected_price,
                best_uuid,
            )

    logger.info(
        "Price selection summary: %d of %d cards had multiple printings",
        multi_printing_count,
        len(result),
    )
    excluded_count = len(name_to_uuids) - len(result)
    logger.info(
        "Price exclusion: %d of %d cards excluded (no CardMarket price available)",
        excluded_count,
        len(name_to_uuids),
    )
    logger.info("Loaded price data (%d cards with prices)", len(result))
    return result, cheapest_uuids


def _printing_data(meta: dict[str, Any], is_abu_only: bool) -> PrintingData:
    """Return the printing data of a card's cheapest printing from that printing's metadata."""
    # rarity: fallback to "rare" for missing/unknown
    raw_rarity = meta.get("rarity", "").lower()
    rarity = raw_rarity if raw_rarity in ("common", "uncommon", "rare", "mythic") else "rare"

    cheapest_printing_year = meta.get("setReleaseYear", 1993)
    if not isinstance(cheapest_printing_year, int) or cheapest_printing_year < 1993:
        cheapest_printing_year = 1993

    # legalities: recognized formats with "Legal" status only. MTGJSON uses lowercase
    # format keys; RECOGNIZED_FORMATS is also lowercase.
    raw_legalities = meta.get("legalities", {})
    legalities = sorted(
        fmt for fmt in RECOGNIZED_FORMATS if raw_legalities.get(fmt, "") == "Legal"
    )

    return PrintingData(
        is_reserved=bool(meta.get("isReserved", False)),
        rarity=rarity,
        printings_count=max(len(meta.get("printings", [])), 1),
        cheapest_printing_year=cheapest_printing_year,
        legalities=legalities,
        is_abu_only=is_abu_only,
    )


def build_printing_data_map(
    allprintings_path: Path,
    allprices_path: Path,
) -> tuple[dict[str, PrintingData], dict[str, float]]:
    """Build the printing-data map: card name -> PrintingData from its cheapest printing.

    Also returns the price map for convenience (avoids re-loading prices).

    Returns:
        (printing_data_map, price_map) where printing_data_map is name->PrintingData
        derived from the cheapest printing's data.
    """
    name_to_uuids, uuid_meta = build_name_to_uuids(allprintings_path)

    legal_uuids = {
        uuid for uuid, meta in uuid_meta.items()
        if meta.get("is_constructed_legal", False)
    }
    logger.info(
        "Constructed-legal UUIDs: %d of %d total",
        len(legal_uuids), len(uuid_meta),
    )

    price_map, cheapest_uuids = build_price_map_with_uuids(
        allprices_path, name_to_uuids, legal_uuids=legal_uuids,
    )

    printing_data_map: dict[str, PrintingData] = {}
    for name, cheapest_uuid in cheapest_uuids.items():
        card_legal_uuids = [u for u in name_to_uuids.get(name, []) if u in legal_uuids]
        printing_data_map[name] = _printing_data(
            uuid_meta.get(cheapest_uuid, {}),
            _compute_is_abu_only(card_legal_uuids, uuid_meta),
        )

    logger.info("Built printing data (%d cards)", len(printing_data_map))
    return printing_data_map, price_map
