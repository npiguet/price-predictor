"""The provenance join on disk.

The join's cases are the whole contract — a key resolves, a key was
deduplicated away, a trait exists only at runtime, or the sidecar does not
describe the card at all, and only the last may fail — and are pinned on the
domain sidecar in ``tests/unit/effects/domain/test_provenance_resolution.py``.
Here: the alignment rule, the file form, and the cache that reads it.
"""

from __future__ import annotations

import errno
import json
from dataclasses import replace
from pathlib import Path

import pytest

from effects.domain.provenance import (
    BuiltTrait,
    KeyResolution,
    ProvenanceKey,
    ProvenanceSidecar,
    RoleSpan,
    SidecarError,
    SidecarLine,
    SubAbilityLink,
)
from effects.infrastructure import sidecar_io as _sidecar_io
from effects.infrastructure.sidecar_io import (
    SidecarCache,
    read_sidecar,
    sidecar_from_dict,
    sidecar_path_for,
    sidecar_to_dict,
)
from tests.unit.effects.file_builders import write_sidecar

_SCRIPT = "cardsfolder/a/ajanis_pridemate.txt"
_TRIGGER = ProvenanceKey(_SCRIPT, 0, "trigger", 0)
_STATIC = ProvenanceKey(_SCRIPT, 0, "static", 0)
_DROPPED = ProvenanceKey(_SCRIPT, 0, "static", 2)
#: A gap inside the declared ``static`` range: the fixture declares index 0 on
#: a line and index 2 as dropped, so index 1 is in neither list while the
#: converter demonstrably parsed around it. The only remaining mismatch shape.
_ABSENT = ProvenanceKey(_SCRIPT, 0, "static", 1)


def _sidecar() -> ProvenanceSidecar:
    """One card whose line 3 merged a trigger and a static, plus a dropped trait."""
    return ProvenanceSidecar(
        card="Ajani's Pridemate",
        script_file=_SCRIPT,
        lines=(
            SidecarLine(
                line_index=0, line_kind="keyword", provenance=(),
                script_text="Flying", prose_offset=0,
            ),
            SidecarLine(
                line_index=3,
                line_kind="triggered",
                provenance=(_TRIGGER, _STATIC),
                sub_ability_links=(SubAbilityLink(path=(0,), label="DBPutCounter"),),
                script_api_type="PutCounter",
                script_param_keys=("Defined", "CounterType", "CounterNum"),
                script_text=(
                    "DB$ PutCounter | Defined$ Self | CounterType$ P1P1 | "
                    "CounterNum$ 1"
                ),
                role_spans=(
                    RoleSpan(0, 34, "trigger-condition"),
                    RoleSpan(35, 71, "effect"),
                ), prose_offset=0,
            ),
        ),
        dropped_keys=(_DROPPED,),
    )


class TestRowAlignment:
    def test_the_row_is_the_position_not_the_rendered_line_index(self):
        """``line_index`` points into the .txt; the cache row is the array slot."""
        sidecar = _sidecar()
        assert sidecar.lines[1].line_index == 3
        assert sidecar.row_for(_TRIGGER) == 1

    def test_a_merged_line_carries_several_keys_that_share_one_row(self):
        sidecar = _sidecar()
        assert sidecar.row_for(_TRIGGER) == sidecar.row_for(_STATIC) == 1
        assert len(sidecar.lines[1].provenance) == 2


class TestSerialization:
    def test_a_sidecar_round_trips(self):
        sidecar = _sidecar()
        assert sidecar_from_dict(sidecar_to_dict(sidecar)) == sidecar

    def test_per_line_keys_omit_the_script_file(self):
        data = sidecar_to_dict(_sidecar())
        assert "script_file" not in data["lines"][1]["provenance"][0]
        assert data["script_file"] == _SCRIPT

    def test_the_file_is_written_beside_the_converted_text(self, tmp_path):
        txt = tmp_path / "a" / "ajanis_pridemate.txt"
        path = sidecar_path_for(txt)
        assert path.name == "ajanis_pridemate.provenance.json"
        assert path.parent == txt.parent

    def test_a_written_sidecar_reads_back(self, tmp_path):
        path = sidecar_path_for(tmp_path / "a" / "ajanis_pridemate.txt")
        write_sidecar(_sidecar(), path)
        assert read_sidecar(path) == _sidecar()

    def test_every_converter_written_sidecar_reads_and_writes_back_member_for_member(self):
        """The sidecars above are written by this test's own builder; these are
        the ones Java's ``convert`` wrote for the gen-3 fixture: nothing they
        hold is dropped, renamed or reordered on a read and a write."""
        from tests.unit.effects.builders import GEN3_SIDECAR_FOLDERS

        paths = sorted(p for folder in GEN3_SIDECAR_FOLDERS
                       for p in folder.rglob("*.provenance.json"))
        assert len(paths) > 600
        for path in paths:
            raw = json.loads(path.read_text(encoding="utf-8"))
            assert json.dumps(sidecar_to_dict(read_sidecar(path))) == json.dumps(raw), path.name

    def test_a_missing_sidecar_raises_rather_than_reading_as_empty(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_sidecar(tmp_path / "never_converted.provenance.json")


class TestSidecarCache:
    def _write_trees(self, tmp_path):
        """The same filename in two trees, with different content."""
        cards = tmp_path / "cardsfolder"
        tokens = tmp_path / "tokenscripts"
        write_sidecar(
            _sidecar(), sidecar_path_for(cards / "a" / "ajanis_pridemate.txt"),
        )
        token_script = "tokenscripts/ajanis_pridemate.txt"
        write_sidecar(
            ProvenanceSidecar(
                card="Ajani's Pridemate token",
                script_file=token_script,
                lines=(
                    SidecarLine(
                        line_index=0, line_kind="keyword",
                        provenance=(ProvenanceKey(token_script, 0, "static", 0),), prose_offset=0,
                    ),
                ),
            ),
            sidecar_path_for(tokens / "ajanis_pridemate.txt"),
        )
        return SidecarCache({"cardsfolder": cards, "tokenscripts": tokens})

    def test_one_filename_resolves_differently_per_tree(self, tmp_path):
        cache = self._write_trees(tmp_path)
        assert cache.get(_SCRIPT).card == "Ajani's Pridemate"
        assert cache.get("tokenscripts/ajanis_pridemate.txt").card == (
            "Ajani's Pridemate token"
        )

    def test_the_letter_keyed_and_flat_layouts_both_resolve(self, tmp_path):
        cache = self._write_trees(tmp_path)
        assert cache.path_for(_SCRIPT).parts[-2] == "a"
        assert cache.path_for("tokenscripts/ajanis_pridemate.txt").parts[-2] == (
            "tokenscripts"
        )

    def test_a_card_is_read_once(self, tmp_path):
        cache = self._write_trees(tmp_path)
        assert cache.get(_SCRIPT) is cache.get(_SCRIPT)

    def test_the_cache_keeps_a_bounded_number_of_cards_and_rereads_an_evicted_one(
        self, tmp_path,
    ):
        """A step worker holds its cache for the whole run: it keeps the most
        recently read cards only, and a card read again after eviction is the
        same sidecar."""
        cache = self._write_trees(tmp_path)
        cache._cache.capacity = 1
        first = cache.get(_SCRIPT)
        cache.get("tokenscripts/ajanis_pridemate.txt")
        assert len(cache._cache) == 1
        again = cache.get(_SCRIPT)
        assert again is not first
        assert again == first

    def test_an_unconfigured_tree_fails_loudly(self, tmp_path):
        cache = self._write_trees(tmp_path)
        with pytest.raises(KeyError, match="no converted root configured"):
            cache.get("altered-card-scripts/whatever.txt")

    def test_the_join_reports_an_unconfigured_tree_apart_from_an_unconverted_script(
        self, tmp_path,
    ):
        """``validate-corpus`` leaves the first unchecked and fails the second."""
        from effects.domain.provenance import KeyResolution, ProvenanceKey

        cache = self._write_trees(tmp_path)
        altered_card = ProvenanceKey("altered-card-scripts/whatever.txt", 0, "spell", 0)
        unconverted = ProvenanceKey("cardsfolder/b/bird_token.txt", 0, "spell", 0)
        assert cache.resolution_of(altered_card) is KeyResolution.UNCONFIGURED_TREE
        assert cache.resolution_of(unconverted) is KeyResolution.UNCONVERTED

    def test_a_script_that_was_never_converted_raises_key_error(self, tmp_path):
        """A token entity's key names a card the converted corpus does not hold.

        The collector files a token's provenance under ``cardsfolder/`` from its
        sanitized name, while tokens convert into ``output/tokenscripts/`` under
        Forge's own script filenames, so the path resolves to nothing. It is a
        KeyError rather than a FileNotFoundError because callers already treat an
        unresolvable key as a context ability that contributes no text, and a
        distinct exception type made that handling miss this case.
        """
        cache = self._write_trees(tmp_path)
        with pytest.raises(KeyError, match="never converted"):
            cache.get("cardsfolder/b/bird_token.txt")

    def test_an_unresolvable_key_is_counted_rather_than_swallowed(self, tmp_path):
        # 0.07% of the corpus is unresolvable today. A conversion that broke
        # would raise that share without changing the shape of a run, so the
        # count is what an operator has to be able to see.
        cache = self._write_trees(tmp_path)
        bird = ProvenanceKey("cardsfolder/b/bird_token.txt", 0, "spell", 0)
        for _ in range(3):
            assert cache.line_for(bird) is None
        assert cache.line_for(ProvenanceKey("cardsfolder/c/clue_token.txt", 0, "spell", 0)) is None
        assert cache.join_gaps().unresolved == {
            "cardsfolder/b/bird_token.txt": 3,
            "cardsfolder/c/clue_token.txt": 1,
        }

    def test_line_for_returns_none_for_a_never_converted_script(self, tmp_path):
        cache = self._write_trees(tmp_path)
        key = ProvenanceKey("cardsfolder/b/bird_token.txt", 0, "static", 0)
        assert cache.line_for(key) is None

    def test_line_or_none_reads_every_gap_as_no_line(self, tmp_path):
        """One policy for a reader that tolerates gaps: a dropped key, a script
        never converted, a tree this run has no root for, and a key the sidecar
        does not describe all read as no line."""
        cache = self._write_trees(tmp_path)
        assert cache.line_or_none(_TRIGGER).script_api_type == "PutCounter"
        for key in (
            _DROPPED,
            ProvenanceKey("cardsfolder/b/bird_token.txt", 0, "static", 0),
            ProvenanceKey("altered-card-scripts/shock_altered_card.txt", 0, "spell", 0),
            _ABSENT,
        ):
            assert cache.line_or_none(key) is None

    def test_line_or_none_counts_the_keys_of_a_tree_the_run_has_no_root_for(
            self, tmp_path, caplog):
        """Read as no line, yet never hidden: counted by tree, the first
        reported, since a run missing a tree's root reads all its texts as none."""
        cache = self._write_trees(tmp_path)
        key = ProvenanceKey("altered-card-scripts/shock_altered_card.txt", 0, "spell", 0)
        with caplog.at_level("WARNING"):
            for _ in range(3):
                assert cache.line_or_none(key) is None
        assert cache.join_gaps().unconfigured == {"altered-card-scripts": 3}
        warned = [r.getMessage() for r in caplog.records
                  if "altered-card-scripts" in r.getMessage()]
        assert len(warned) == 1

    def test_the_join_gaps_travel_as_what_each_take_added(self, tmp_path):
        """A pool worker's cache outlives a shard: each take hands back what
        that shard added, and the caller's sum is the whole run's."""
        from effects.infrastructure.sidecar_io import JoinGaps

        cache = self._write_trees(tmp_path)
        altered_card = ProvenanceKey("altered-card-scripts/shock_altered_card.txt", 0, "spell", 0)
        cache.line_or_none(altered_card)
        cache.line_or_none(_ABSENT)
        first = cache.take_join_gaps()
        cache.line_or_none(altered_card)
        cache.line_or_none(ProvenanceKey("cardsfolder/b/bird_token.txt", 0, "static", 0))
        second = cache.take_join_gaps()
        assert first.unconfigured == {"altered-card-scripts": 1}
        assert first.undescribed == {_SCRIPT: 1}
        assert second.unconfigured == {"altered-card-scripts": 1} and not second.undescribed
        assert second.unresolved == {"cardsfolder/b/bird_token.txt": 1}
        total = JoinGaps()
        total.merge(first)
        total.merge(second)
        assert total == cache.join_gaps()
        assert any(line.startswith("keys read as no line, unconfigured: 1")
                   for line in total.report_lines())

    def test_line_or_none_counts_the_keys_a_sidecar_does_not_describe(self, tmp_path):
        """That case is the join's fail-loudly one: tolerated here, never hidden."""
        cache = self._write_trees(tmp_path)
        for _ in range(2):
            cache.line_or_none(_ABSENT)
        cache.line_or_none(_DROPPED)
        assert cache.join_gaps().undescribed == {_SCRIPT: 2}

    def test_script_text_is_the_line_s_normalized_script(self, tmp_path):
        """Normalized, the form the holdout hashes; None wherever the join
        gives no line or the line carries no script."""
        cache = self._write_trees(tmp_path)
        assert cache.script_text(_STATIC) == (
            "DB$ PutCounter | Defined$ Self | CounterType$ P1P1 | CounterNum$ 1"
        )
        assert cache.script_text(_DROPPED) is None
        token = ProvenanceKey("tokenscripts/ajanis_pridemate.txt", 0, "static", 0)
        assert cache.script_text(token) is None

    def test_the_cache_joins_a_record_key_to_its_row(self, tmp_path):
        cache = self._write_trees(tmp_path)
        assert cache.get(_TRIGGER.script_file).row_for(_TRIGGER) == 1
        assert cache.line_for(_TRIGGER).script_api_type == "PutCounter"

    def test_keys_alike_but_for_their_file_join_each_its_own_card_s_line(self):
        """Over the converter's own sidecars: two cards' keys that differ only
        in ``script_file`` (both a first trigger, say) never join one card's
        line; each joins the line its own sidecar renders for it."""
        from tests.unit.effects.builders import GEN3_SIDECAR_FOLDERS

        cache = SidecarCache({folder.name: folder for folder in GEN3_SIDECAR_FOLDERS})
        shared = _keys_shared_across_files(GEN3_SIDECAR_FOLDERS)
        assert len(shared) > 10
        for pairs in shared:
            for key, _ in pairs:
                _check_joins_its_own_line(cache, key)

    def test_a_saga_s_chapter_trigger_joins_its_own_chapter_line(self):
        """Over the converter's own sidecars of every saga the fixture names:
        each chapter line declares its chapters' ``built`` keys, the trigger
        the saga keyword built for that chapter, and each joins its own line;
        no line declares the bare keyword key. A line printing two chapters
        ("III, IV —", Down, Down to Goblin Town) holds both, in chapter
        order."""
        from tests.unit.effects.builders import GEN3_SIDECAR_FOLDERS

        cache = SidecarCache({folder.name: folder for folder in GEN3_SIDECAR_FOLDERS})
        sagas = _saga_scripts(GEN3_SIDECAR_FOLDERS[0])
        assert len(sagas) >= 2, sagas
        shared = [_check_saga_chapters(cache, script) for script in sagas]
        assert any(shared), "no saga of the fixture prints two chapters on one line"


def _keys_shared_across_files(folders) -> list[list]:
    """``(key, line)`` pairs grouped by the key's shape (face, trait kind,
    index, option), keeping the shapes that more than one script file holds."""
    sidecars = [read_sidecar(path) for folder in folders
                for path in sorted(folder.rglob("*.provenance.json"))]
    by_shape: dict[tuple, list] = {}
    for sidecar in sidecars:
        for line in sidecar.lines:
            for key in line.provenance:
                shape = (key.face, key.trait_kind, key.index_within_kind, key.option)
                by_shape.setdefault(shape, []).append((key, line))
    return [pairs for pairs in by_shape.values()
            if len({key.script_file for key, _ in pairs}) > 1]


def _check_joins_its_own_line(cache: SidecarCache, key: ProvenanceKey) -> None:
    joined = cache.line_for(key)
    assert key in joined.provenance, key
    assert joined in cache.get(key.script_file).lines, key


def _check_saga_chapters(cache: SidecarCache, script: str) -> bool:
    """Each chapter line of ``script`` declares its chapters' ``built`` keys,
    in chapter order, and each joins its line; the bare keyword key acts as
    ``AMBIGUOUS``. True where a line prints two chapters."""
    chapters = [line for line in cache.get(script).lines if line.line_kind == "chapter"]
    assert len(chapters) >= 2, script
    held = [(key, line) for line in chapters for key in line.provenance]
    keyword = held[0][0].without_built()
    assert [key for key, _ in held] == [
        replace(keyword, built=BuiltTrait("trigger", chapter)) for chapter in range(len(held))
    ], script
    assert all(cache.line_for(key) == line for key, line in held), script
    assert cache.resolution_of(keyword) is KeyResolution.AMBIGUOUS, script
    return len(held) > len(chapters)


def _saga_scripts(folder: Path) -> list[str]:
    """The script file of every sidecar under ``folder`` with a chapter line."""
    return [f"cardsfolder/{path.relative_to(folder).as_posix()}".replace(
                ".provenance.json", ".txt")
            for path in sorted(folder.rglob("*.provenance.json"))
            if '"chapter"' in path.read_text(encoding="utf-8")]


class TestTheAlteredCardTreeHasNoProse:
    """An altered card's sidecar sits beside a Forge *source* script, not a converted
    one, so reading a line of it as prose would encode script grammar as if it
    were card text — and it would look like a working run."""

    def _cache(self, tmp_path):
        altered_cards = tmp_path / "altered-card-scripts"
        script = "altered-card-scripts/lightning_bolt_altered_0.txt"
        key = ProvenanceKey(script, 0, "spell", 0)
        write_sidecar(
            ProvenanceSidecar(
                card="Lightning Bolt Altered 0",
                script_file=script,
                lines=(
                    SidecarLine(
                        line_index=0, line_kind="spell", provenance=(key,),
                        script_text="SP$ DealDamage | NumDmg$ 7", prose_offset=0,
                    ),
                ),
            ),
            sidecar_path_for(altered_cards / "lightning_bolt_altered_0.txt"),
        )
        # The .txt beside it is the source script the collector played.
        (altered_cards / "lightning_bolt_altered_0.txt").write_text(
            "Name:Lightning Bolt Altered 0\nTypes:Instant\n", encoding="utf-8",
        )
        return SidecarCache({"altered-card-scripts": altered_cards}), key

    def test_an_altered_card_key_has_no_prose(self, tmp_path):
        cache, key = self._cache(tmp_path)
        assert cache.prose_for(key) is None

    def test_the_line_still_resolves(self, tmp_path):
        """Only the prose surface is absent; the join itself is ordinary."""
        cache, key = self._cache(tmp_path)
        assert cache.get(key.script_file).row_for(key) == 0
        assert cache.line_for(key).script_text == "SP$ DealDamage | NumDmg$ 7"


class TestTheProseSplit:
    """Where a line's prose starts is the converter's answer, not a re-parse.

    A continuation line of a multi-line description has no ``kind[n]: ``
    prefix, so cutting it at its first ``": "`` would take ``{T}: `` off it as
    though it were one and shift every role span on it.
    """

    _RENDERED = ["static: creatures you control have:", "{T}: add {G}."]

    def _line(self, index, prose_offset):
        return SidecarLine(
            line_index=index, line_kind="static", provenance=(),
            prose_offset=prose_offset,
        )

    def test_a_continuation_line_keeps_its_colon(self):
        assert self._line(1, 0).prose_in(self._RENDERED) == "{T}: add {G}."

    def test_a_prefixed_line_starts_after_its_prefix(self):
        line = self._line(0, len("static: "))
        assert line.prose_in(self._RENDERED) == "creatures you control have:"

    def test_the_offset_round_trips(self):
        sidecar = ProvenanceSidecar(
            card="Test", script_file=_SCRIPT,
            lines=(self._line(0, 8), self._line(1, 0)),
        )
        data = sidecar_to_dict(sidecar)
        assert [line["prose_offset"] for line in data["lines"]] == [8, 0]
        assert sidecar_from_dict(data) == sidecar

    def test_a_sidecar_without_the_offset_is_refused(self):
        """No reader guesses the split: reconvert the tree."""
        sidecar = ProvenanceSidecar(
            card="Test", script_file=_SCRIPT, lines=(self._line(0, 8),),
        )
        data = sidecar_to_dict(sidecar)
        del data["lines"][0]["prose_offset"]
        with pytest.raises(SidecarError, match="prose_offset"):
            sidecar_from_dict(data)


class TestATransientOpenFailureIsRetried:
    """A two-hour build must not die on one file another process held open.

    A survey worker died fifteen minutes into a corpus rebuild on
    ``OSError: [Errno 22] Invalid argument`` opening a sidecar that was intact
    and parsed fine afterwards. Nothing about the file was wrong, so the read
    is retried. Each test zeroes the backoff, because the waiting is not what
    is under test -- how many times the file is opened is.
    """

    @pytest.fixture(autouse=True)
    def _no_waiting(self, monkeypatch):
        monkeypatch.setattr(_sidecar_io, "_SIDECAR_RETRY_DELAY", 0.0)

    def _written(self, tmp_path):
        path = sidecar_path_for(tmp_path / "ajanis_pridemate.txt")
        write_sidecar(_sidecar(), path)
        return path

    def test_a_read_that_succeeds_on_the_third_attempt_still_loads(
        self, tmp_path, monkeypatch, caplog,
    ):
        path = self._written(tmp_path)
        good = path.read_text(encoding="utf-8")
        attempts = []

        def flaky(self, *args, **kwargs):
            attempts.append(1)
            if len(attempts) <= 2:
                raise OSError(errno.EINVAL, "Invalid argument")
            return good

        monkeypatch.setattr(Path, "read_text", flaky)

        with caplog.at_level("WARNING"):
            loaded = read_sidecar(path)

        assert len(attempts) == 3
        assert loaded.card == "Ajani's Pridemate"
        assert str(path) in caplog.text

    def test_a_missing_sidecar_is_not_retried(self, tmp_path, monkeypatch):
        """Absence is an answer: SidecarCache reports it as an unconverted
        script, and waiting out the backoff first would slow every ordinary
        run for nothing."""
        path = self._written(tmp_path)
        attempts = []

        def missing(self, *args, **kwargs):
            attempts.append(1)
            raise FileNotFoundError(errno.ENOENT, "No such file or directory")

        monkeypatch.setattr(Path, "read_text", missing)

        with pytest.raises(FileNotFoundError):
            read_sidecar(path)

        assert len(attempts) == 1

    def test_an_errno_that_is_not_transient_propagates_at_once(
        self, tmp_path, monkeypatch,
    ):
        path = self._written(tmp_path)
        attempts = []

        def broken(self, *args, **kwargs):
            attempts.append(1)
            raise OSError(errno.EISDIR, "Is a directory")

        monkeypatch.setattr(Path, "read_text", broken)

        with pytest.raises(OSError, match="Is a directory"):
            read_sidecar(path)

        assert len(attempts) == 1

    def test_a_lock_that_never_clears_raises_the_last_error(
        self, tmp_path, monkeypatch,
    ):
        path = self._written(tmp_path)
        attempts = []

        def always_locked(self, *args, **kwargs):
            attempts.append(1)
            raise PermissionError(errno.EACCES, "Permission denied")

        monkeypatch.setattr(Path, "read_text", always_locked)

        with pytest.raises(PermissionError):
            read_sidecar(path)

        assert len(attempts) == _sidecar_io._SIDECAR_READ_ATTEMPTS


class TestOptionKeys:
    """A charm mode's key carries ``option``; a root or plain key does not (FR-005a)."""

    _SCRIPT = "cardsfolder/c/cryptic_command.txt"

    def _sidecar(self) -> ProvenanceSidecar:
        root = ProvenanceKey(self._SCRIPT, 0, "spell", 0)
        return ProvenanceSidecar(
            card="cryptic command", script_file=self._SCRIPT,
            lines=(
                SidecarLine(line_index=3, line_kind="spell", provenance=(root,),
                            script_text="CharmNum$ 2 | Choices$ SV1,SV2 | SP$ Charm",
                            prose_offset=0),
                SidecarLine(line_index=4, line_kind="option",
                            provenance=(ProvenanceKey(self._SCRIPT, 0, "spell", 0, 0),),
                            script_text="SV1: DB$ Counter", prose_offset=0),
                SidecarLine(line_index=5, line_kind="option",
                            provenance=(ProvenanceKey(self._SCRIPT, 0, "spell", 0, 1),),
                            script_text="SV1: DB$ Draw | NumCards$ 1", prose_offset=0),
            ),
            dropped_keys=(ProvenanceKey(self._SCRIPT, 1, "spell", 0, 3),),
        )

    def test_round_trip_keeps_the_option_component(self):
        sidecar = self._sidecar()
        assert sidecar_from_dict(sidecar_to_dict(sidecar)) == sidecar

    def test_option_is_written_only_when_set(self):
        data = sidecar_to_dict(self._sidecar())
        assert data["lines"][0]["provenance"] == [
            {"face": 0, "trait_kind": "spell", "index_within_kind": 0}
        ]
        assert data["lines"][1]["provenance"][0]["option"] == 0
        assert data["dropped_keys"][0]["option"] == 3

class TestSidecarRoots:
    """``--cards-folder`` values to a cache's ``tree -> folder`` (FR-063b)."""

    def test_a_folder_named_for_its_tree_is_that_tree(self):
        from effects.infrastructure.sidecar_io import tree_of_folder

        assert tree_of_folder(Path("output/cardsfolder/")) == "cardsfolder"
        assert tree_of_folder(Path("output/tokenscripts")) == "tokenscripts"

    def test_a_kept_aside_copy_keeps_its_original_tree(self):
        from effects.infrastructure.sidecar_io import sidecar_roots

        roots = sidecar_roots(
            [Path("output/old-cardsfolder"), Path("output/old-tokenscripts")],
            Path("output/effects/altered-card-scripts"),
        )
        assert roots == {
            "cardsfolder": Path("output/old-cardsfolder"),
            "tokenscripts": Path("output/old-tokenscripts"),
            "altered-card-scripts": Path("output/effects/altered-card-scripts"),
        }

    def test_the_script_vocabularies_read_every_segment(self, tmp_path):
        from effects.infrastructure.sidecar_io import script_vocabularies

        key = ProvenanceKey("cardsfolder/a/a.txt", 0, "spell", 0)
        write_sidecar(ProvenanceSidecar(
            card="a", script_file="cardsfolder/a/a.txt",
            lines=(SidecarLine(
                0, "spell", (key,), script_api_type="Draw",
                script_param_keys=("NumCards", "SP", "SubAbility"),
                script_text="NumCards$ 1 | SP$ Draw | SubAbility$ SV1 "
                            "[SEG] SV1: DB$ Pump | NumAtt$ +1", prose_offset=0,
            ),),
        ), tmp_path / "cardsfolder" / "a" / "a.provenance.json")
        api_types, keys = script_vocabularies([tmp_path / "cardsfolder"])
        assert api_types == ["Draw"]
        assert {"DB", "NumAtt", "NumCards", "SP", "SubAbility"} <= set(keys)


class TestLoadTreeTexts:
    """The holdout's token carriers, read straight off a converted tree."""

    def test_each_script_file_maps_to_its_lines_script_texts(self, tmp_path):
        from effects.infrastructure.sidecar_io import load_tree_texts

        key = ProvenanceKey("tokenscripts/goblin.txt", 0, "spell", 1)
        write_sidecar(
            ProvenanceSidecar(
                card="goblin", script_file="tokenscripts/goblin.txt",
                lines=(
                    SidecarLine(line_index=0, line_kind="spell", provenance=(key,),
                                script_text="SP$ DealDamage | NumDmg$ 1", prose_offset=0),
                    SidecarLine(line_index=1, line_kind="keyword", provenance=(), prose_offset=0),
                ),
            ),
            sidecar_path_for(tmp_path / "tokenscripts" / "goblin.txt"),
        )
        assert load_tree_texts(tmp_path / "tokenscripts") == {
            "tokenscripts/goblin.txt": ["SP$ DealDamage | NumDmg$ 1"],
        }

    def test_a_missing_tree_is_empty(self, tmp_path):
        from effects.infrastructure.sidecar_io import load_tree_texts

        assert load_tree_texts(tmp_path / "absent") == {}
        assert load_tree_texts(None) == {}


class TestTheTreeWalk:
    def test_every_sidecar_is_read_recursively_in_path_order(self, tmp_path):
        from effects.infrastructure.sidecar_io import iter_sidecars

        for script in ("cardsfolder/b/bear.txt", "cardsfolder/a/ant.txt"):
            write_sidecar(
                ProvenanceSidecar(card=script, script_file=script, lines=()),
                sidecar_path_for(tmp_path / script),
            )
        (tmp_path / "cardsfolder" / "a" / "ant.txt").write_text("not a sidecar")
        found = [sidecar.script_file for _path, sidecar in iter_sidecars(tmp_path)]
        assert found == ["cardsfolder/a/ant.txt", "cardsfolder/b/bear.txt"]
