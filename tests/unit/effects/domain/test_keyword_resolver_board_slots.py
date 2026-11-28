"""A board line's bare keyword key is read through its slots, so a saga's key
(naming its chapter lines by design) is no ambiguous lookup."""

from __future__ import annotations

from types import SimpleNamespace

from effects.domain.damage_step_keywords import KeywordResolver
from tests.unit.effects.builders import GEN3_SIDECAR_FOLDERS
from tests.unit.effects.infrastructure.test_sidecar_io import SidecarCache, _saga_scripts


def test_a_sagas_bare_keyword_key_counts_no_ambiguous_lookup():
    cache = SidecarCache({folder.name: folder for folder in GEN3_SIDECAR_FOLDERS})
    script = _saga_scripts(GEN3_SIDECAR_FOLDERS[0])[0]
    chapter = next(line for line in cache.get(script).lines if line.line_kind == "chapter")
    bare = chapter.provenance[0].without_built()
    entity = SimpleNamespace(
        granted_temporary=SimpleNamespace(keywords=()), ability_keys=(bare,))

    assert KeywordResolver(cache).keywords_of(entity) == set()

    assert not cache.join_gaps().ambiguous
