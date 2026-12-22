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
    Conversion,
    ConversionRefused,
    collection_version,
    is_full_commit,
)
from forge_runner.conversion_record._trees import (
    SIDECAR_SUFFIX,
    collection_conversion,
    sidecar_digest,
    sidecar_paths,
    trees_conversion,
)
from forge_runner.conversion_record._writer import convert_and_record

__all__ = [
    "SIDECAR_SUFFIX",
    "Conversion",
    "ConversionRefused",
    "collection_conversion",
    "collection_version",
    "convert_and_record",
    "is_full_commit",
    "record_collection",
    "recorded_collection_version",
    "require_joinable",
    "sidecar_digest",
    "sidecar_paths",
    "trees_conversion",
]
