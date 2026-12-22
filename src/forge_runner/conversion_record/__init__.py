"""The conversion record in ``run.json``: which Forge and connector a converted tree came from.

``convert`` writes it; a collection checks it before its workers start, and
``build-corpus`` before it joins records to sidecars. Hides the record's member
names, the rules two conversions are compared by, the connector JAR's manifest
attributes and the digests of card scripts, sidecars and connector key code.
"""

from forge_runner.conversion_record._records import (
    record_collection,
    recorded_collection_version,
    require_joinable,
)
from forge_runner.conversion_record._rules import (
    CONVERSION_MEMBER,
    Conversion,
    ConversionRefused,
    collection_version,
    is_full_commit,
)
from forge_runner.conversion_record._trees import (
    CARD_TREE,
    SIDECAR_SUFFIX,
    TOKEN_TREE,
    collection_conversion,
    connector_digest,
    record_conversion,
    script_digest,
    scripts_checkout,
    sidecar_digest,
    sidecar_paths,
    trees_conversion,
)

__all__ = [
    "CARD_TREE",
    "CONVERSION_MEMBER",
    "SIDECAR_SUFFIX",
    "TOKEN_TREE",
    "Conversion",
    "ConversionRefused",
    "collection_conversion",
    "collection_version",
    "connector_digest",
    "is_full_commit",
    "record_collection",
    "record_conversion",
    "recorded_collection_version",
    "require_joinable",
    "script_digest",
    "scripts_checkout",
    "sidecar_digest",
    "sidecar_paths",
    "trees_conversion",
]
