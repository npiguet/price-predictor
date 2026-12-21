"""Every collecting command records its resolved caps in ``run.json`` under
the caps' field names (``CollectionCaps.as_document``)."""

from __future__ import annotations

from dataclasses import fields

from effects.domain.collection_caps import CollectionCaps


def test_a_cap_set_is_recorded_field_by_field_with_its_rule_lists_as_lists():
    caps = CollectionCaps(
        mana_cap=3, playability_rate=0.5, probe_keywords="deathtouch", random_player_share=0.25,
        random_player_probability=0.5, count_dropped_events=True, aimed_at=("704.5f",),
        directed_fork_rules=("704.5f", "702.19e"), directed_rule_probabilities={"704.5f": 0.75},
        max_records_per_game=100,
    )

    document = caps.as_document()

    assert list(document) == [spec.name for spec in fields(CollectionCaps)]
    assert document["mana_cap"] == 3
    assert document["count_dropped_events"] is True
    assert document["aimed_at"] == ["704.5f"]
    assert document["directed_fork_rules"] == ["704.5f", "702.19e"]
    assert document["directed_rule_probabilities"] == {"704.5f": 0.75}


def test_a_run_aimed_at_no_rule_records_a_null():
    assert CollectionCaps().as_document()["aimed_at"] is None
