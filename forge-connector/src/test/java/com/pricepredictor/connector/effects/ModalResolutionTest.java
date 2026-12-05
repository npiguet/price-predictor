package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static com.pricepredictor.connector.effects.RecordEvents.eventTypes;
import static com.pricepredictor.connector.effects.RecordAbilities.linkOf;
import static com.pricepredictor.connector.effects.RecordAbilities.optionOf;
import static com.pricepredictor.connector.effects.RecordPicks.records;
import static com.pricepredictor.connector.effects.RecordText.stateOf;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A modal resolution as one cost half and one effect half per chosen mode
 * (FR-029a–e).
 *
 * <p>The modes are chained exactly as the engine chains them —
 * {@code CharmEffect.chainAbilities} on a real charm's own {@code Choices$}
 * — and the clause hook is driven the way {@code AbilityUtils.resolveApiAbility}
 * drives it, with the clone that is about to resolve. What is not here is the
 * engine resolving the charm, which needs a running game and belongs to the
 * integration runs; what is here is everything the collectors decide about a clause once
 * they are handed one, which is where a wrong option or a merged half would
 * come from.
 */
@ExtendWith(ForgeExtension.class)
class ModalResolutionTest {

    @TempDir
    Path tempDir;

    /** Why a fork test skips on a stock checkout. */
    private static final String STOCK_FORK =
            "to split a fork's modes; a stock fork writes one root half";

    /**
     * The charm spell of a real card, activated by {@code owner}, in a game
     * with two players so a snapshot has a life total to move.
     */
    private static SpellAbility charmOf(Game game, Player owner, String cardName) {
        return TestBoard.charmOf(TestBoard.card(game, owner, cardName), owner);
    }

    // ── the keys ────────────────────────────────────────────────────────

    /** A chosen mode's clone keys to the charm's line plus its Choices$ position. */
    @Test
    void aModeCloneResolvesToTheRootKeyWithItsOption() {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility charm = charmOf(game, game.getPlayers().get(0), "Boros Charm");
        List<AbilitySub> clones = TestBoard.chain(charm, 0, 2);

        ProvenanceKey root = ProvenanceResolver.resolve(charm).key();
        assertModeClonesKeyUnderTheRoot(root, clones);
    }

    /** A mode's own sub-abilities resolve under the mode, and open no mode of their own. */
    @Test
    void aModesOwnSubAbilityCarriesTheModesOptionAndOpensNoMode() {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility charm = charmOf(game, game.getPlayers().get(0), "Season of Gathering");
        // Mode 0 is "put a +1/+1 counter", which chains a pump and a cleanup.
        List<AbilitySub> clones = TestBoard.chain(charm, 0);
        assertTrue(clones.size() >= 2, "the mode's chain should follow its clone: " + clones);
        AbilitySub mode = clones.get(0);
        AbilitySub pump = clones.get(1);

        ProvenanceKey root = ProvenanceResolver.resolve(charm).key();
        assertEquals(root.withOption(0), ProvenanceResolver.resolve(pump).key());
        assertNotNull(CharmModes.modeStartOf(mode));
        assertNull(CharmModes.modeStartOf(pump), "a sub-ability of a mode opens nothing");
    }

    /**
     * A mode's clauses are numbered down its own option line, the clone as
     * its root (A6): the charm's segment is not on that line, and an earlier
     * mode's clauses are not either.
     */
    @Test
    void aModesClausesAreCountedFromItsOwnClone() {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility boros = charmOf(game, game.getPlayers().get(0), "Boros Charm");
        List<AbilitySub> single = TestBoard.chain(boros, 0, 2);
        assertEquals(EventAttribution.ROOT, EventAttribution.attributedTo(single.get(0)));
        assertEquals(EventAttribution.ROOT, EventAttribution.attributedTo(single.get(1)));

        SpellAbility season = charmOf(game, game.getPlayers().get(0), "Season of Gathering");
        // Mode 0 chains a pump and a cleanup; mode 2 follows them.
        List<AbilitySub> clones = TestBoard.chain(season, 0, 2);
        assertEquals(4, clones.size(), clones.toString());
        assertEquals(List.of(EventAttribution.ROOT, "0", "1", EventAttribution.ROOT),
                clones.stream().map(EventAttribution::attributedTo).toList());
    }

    /** Feature 024 story 3 scenario 13: one mode chosen twice gives two clones under one option. */
    @Test
    void aRepeatedModeIsTwoClonesOfOneOption() {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility charm = charmOf(game, game.getPlayers().get(0), "Brokers Confluence");
        List<AbilitySub> clones = TestBoard.chain(charm, 1, 1, 0);

        assertEquals(3, clones.size());
        assertModeStartOptions(clones, List.of(0, 1, 1));
    }

    // ── the halves ──────────────────────────────────────────────────────

    /**
     * Feature 024 story 3 scenario 12: a "choose two" charm cast with modes 1 and 3
     * writes one cost record through the root line and two effect halves
     * through the option lines, each carrying only its own mode's events, a
     * snapshot taken just before its mode resolved, and all three one link.
     */
    @Test
    void aPatchedWorkerWritesOneEffectHalfPerChosenMode() throws Throwable {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        Player caster = game.getPlayers().get(0);
        SpellAbility charm = charmOf(game, caster, "Boros Charm");
        List<AbilitySub> clones = TestBoard.chain(charm, 0, 2);

        List<String> records = ShardRun.records(tempDir, game, (bracket, collectors) -> {
            bracket.beginBracket(charm);

            collectors.clauses().clauseHandler().invoke(null, HookShapes.clauseResolving(), new Object[]{charm});
            collectors.clauses().clauseHandler().invoke(null, HookShapes.clauseResolving(), new Object[]{clones.get(0)});
            bracket.recordClauseEvent(new EffectEvent(EventType.DAMAGE_DEALT).param(EventParam.AMOUNT, 4));
            // The first mode's effect: a life total that moved, which the
            // second mode's snapshot must show.
            caster.getOpponents().get(0).setLife(16, null);
            collectors.clauses().clauseHandler().invoke(null, HookShapes.clauseResolving(), new Object[]{clones.get(1)});
            bracket.recordClauseEvent(new EffectEvent(EventType.KEYWORD_CHANGE));
            bracket.endBracket(charm.getId(), false);
            bracket.onNextAction();
        });

        assertEquals(3, records.size(), records.toString());
        assertTheCostHalfAndTheOneLink(records);
        assertTheEffectHalvesCarryTheirOwnModes(records);
    }

    /**
     * A mode that fizzled on its own — no target left when it resolved —
     * still gets its half, with nothing in it, under its own option: the
     * other modes' halves are unaffected (FR-029c).
     */
    @Test
    void aModeThatDidNothingKeepsItsOwnEmptyHalf() throws Throwable {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility charm = charmOf(game, game.getPlayers().get(0), "Boros Charm");
        List<AbilitySub> clones = TestBoard.chain(charm, 0, 2);

        List<String> records = ShardRun.records(tempDir, game, (bracket, collectors) -> {
            bracket.beginBracket(charm);
            collectors.clauses().clauseHandler().invoke(null, HookShapes.clauseResolving(), new Object[]{clones.get(0)});
            collectors.clauses().clauseHandler().invoke(null, HookShapes.clauseResolving(), new Object[]{clones.get(1)});
            bracket.recordClauseEvent(new EffectEvent(EventType.KEYWORD_CHANGE));
            bracket.endBracket(charm.getId(), false);
            bracket.onNextAction();
        });

        assertEquals(3, records.size(), records.toString());
        assertTheEmptyFirstHalf(records);
        assertTheKeywordSecondHalf(records);
    }

    /**
     * A charm whose controller turned down what its modes offered, and that
     * did nothing else, is declined, mode by mode: one empty half per chosen
     * mode through its option line, each saying declined, and none through
     * the bare root (FR-029c, FR-042b).
     */
    @Test
    void aDeclinedCharmWritesAnEmptyHalfPerChosenMode() throws Throwable {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility charm = charmOf(game, game.getPlayers().get(0), "Boros Charm");
        List<AbilitySub> clones = TestBoard.chain(charm, 0, 2);

        List<String> records = ShardRun.records(tempDir, game, (bracket, collectors) -> {
            bracket.beginBracket(charm);
            for (AbilitySub clone : clones) {
                collectors.clauses().clauseHandler().invoke(null, HookShapes.clauseResolving(), new Object[]{clone});
                bracket.noteDeclined();
            }
            bracket.endBracket(charm.getId(), false);
            bracket.onNextAction();
        });

        assertEquals(3, records.size(), records.toString());
        for (int i = 1; i < 3; i++) {
            String half = records.get(i);
            assertTrue(half.contains("\"outcome\":\"declined\""), half);
            assertEquals(List.of(), eventTypes(half), half);
            assertEquals(linkOf(records.get(0)), linkOf(half), half);
        }
        assertEquals(0L, optionOf(records.get(1)), records.get(1));
        assertEquals(2L, optionOf(records.get(2)), records.get(2));
    }

    /**
     * Feature 024 story 3 scenario 14: a degraded worker has no clause hook, so no
     * mode ever opens and the one effect half acts through the root line with
     * every chosen mode's events (FR-029e). Disabling the hook is exactly
     * what degraded means here: the bracket is driven without it.
     */
    @Test
    void aDegradedWorkerWritesOneRootHalfWithEveryModesEvents() throws Throwable {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility charm = charmOf(game, game.getPlayers().get(0), "Boros Charm");
        TestBoard.chain(charm, 0, 2);

        // The patched collectors are never handed a clause: the bracket alone
        // is driven, as on a checkout without the hook.
        List<String> records = ShardRun.records(tempDir, game, (bracket, collectors) -> {
            bracket.beginBracket(charm);
            bracket.recordClauseEvent(new EffectEvent(EventType.DAMAGE_DEALT).param(EventParam.AMOUNT, 4));
            bracket.recordClauseEvent(new EffectEvent(EventType.KEYWORD_CHANGE));
            bracket.endBracket(charm.getId(), false);
            bracket.onNextAction();
        });

        assertEquals(2, records.size(), records.toString());
        assertTheRootHalfHoldsBothModesEvents(records);
        assertTheHalfSharesTheCostsLink(records);
    }

    /**
     * A degraded worker is never told a resolution started, so a fizzled
     * charm's modes are never split either: its one half acts through the
     * root line, says fizzled and holds no event (FR-029e, FR-042b).
     */
    @Test
    void aDegradedWorkersFizzledCharmWritesOneRootHalf() throws Throwable {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility charm = charmOf(game, game.getPlayers().get(0), "Boros Charm");
        TestBoard.chain(charm, 0, 2);

        List<String> records = ShardRun.records(tempDir, game, (bracket, collectors) -> {
            bracket.beginBracket(charm);
            bracket.endBracket(charm.getId(), true);
            bracket.onNextAction();
        });

        assertEquals(2, records.size(), records.toString());
        String effect = records.get(1);
        assertFalse(effect.contains("\"option\""), "the root line acts: " + effect);
        assertTrue(effect.contains("\"outcome\":\"fizzled\""), effect);
        assertEquals(List.of(), eventTypes(effect), effect);
    }

    /**
     * FR-029f: an interventional fork of a charm writes one effect half per
     * chosen mode, by the live rule. Fiery Confluence chooses three with
     * repeats; on a board with no artifact its destroy mode has no target and
     * is not offered, so the three halves act through modes 0 and 1 only.
     * The fork resolves for real, through the engine's own clause hook, which
     * is why this test installs the patched collectors and skips on a stock
     * checkout, where no clause hook exists to split the modes and the fork
     * writes one root half (FR-029e).
     */
    @Test
    void aForkedCharmWritesOneEffectHalfPerChosenMode() throws IOException {
        // Started: GameAction.checkStateEffects freezes the stack and returns
        // early on a game that has not, which leaves the fork's stack frozen
        // and the forced ability parked off it.
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player caster = game.getPlayers().get(0);
        Player opponent = game.getPlayers().get(1);
        TestBoard.onBattlefield(game, opponent, "Grizzly Bears");
        // In hand, where the fork's copier can find it: a card in no zone has
        // no counterpart in the copy.
        SpellAbility charm = TestBoard.charmOf(
                TestBoard.inHand(game, caster, "Fiery Confluence"), caster);
        CollectionCaps caps = TestCaps.caps().manaCap(2000).probes(0).build();

        ShardRun.Fork fork = ShardRun.forkedWithClauseHook(
                tempDir, new ShardRun.ForkRun(game, caps, 5L, charm), STOCK_FORK);

        assertTrue(fork.wrote(), "the forced resolution observed something");
        List<String> records = fork.records();
        assertEquals(3, records.size(), records.toString());
        ProvenanceKey root = ProvenanceResolver.resolve(charm).key();
        for (String record : records) {
            assertAForcedHalfHasNoPartner(record);
            assertTrue(List.of(0L, 1L).contains(optionOf(record)),
                    "each half acts through a mode the board offered: " + record);
            assertTrue(record.contains("\"index_within_kind\":" + root.indexWithinKind()), record);
        }
    }

    /**
     * Each half of a forked charm carries the state the same half of an
     * observed resolution of the same modes carries: read at the mode's first
     * clause with the charm on the stack and its card in the stack zone, and
     * with the refs re-read as the charm finishes. The fork draws its modes,
     * so the observed charm is chained with the modes its halves name, on a
     * board built alike.
     */
    @Test
    void aForkedCharmsHalvesCarryTheObservedHalvesStates() throws Throwable {
        Game forkedGame = confluenceBoard();
        ShardRun.Fork fork = ShardRun.forkedWithClauseHook(
                tempDir.resolve("forked"), new ShardRun.ForkRun(forkedGame, TestCaps.caps().manaCap(2000).probes(0).build(), 5L, confluenceIn(forkedGame)), STOCK_FORK);
        assertTrue(fork.wrote(), "the forced resolution observed something");
        List<String> forced = fork.records();
        int[] options = forced.stream().mapToInt(r -> optionOf(r).intValue()).toArray();

        Game observedGame = confluenceBoard();
        SpellAbility charm = confluenceIn(observedGame);
        TestBoard.chain(charm, options);
        List<String> observed = ShardRun.recordsWithClauseHook(
                tempDir.resolve("observed"), observedGame, STOCK_FORK, () -> {
                    observedGame.getStack().addAndUnfreeze(charm);
                    observedGame.getStack().resolveStack();
                    observedGame.getAction().checkStateEffects(false);
                    TestBoard.nextStep(observedGame);
                });
        List<String> halves = records(observed, "resolution");

        assertEquals(options.length, halves.size(), observed.toString());
        for (int i = 0; i < halves.size(); i++) {
            assertTrue(stateOf(forced.get(i)).contains("\"zone\":\"stack\""), forced.get(i));
            assertEquals(stateOf(halves.get(i)), stateOf(forced.get(i)), "half " + i);
        }
    }

    /**
     * A copy of the forced charm is not the forced charm: Double Vision
     * copies the forced Fiery Confluence, the copy resolves first, above it,
     * and its modes carry the charm's key. They cut no half: the record is
     * the forced charm's three halves, one per mode it chose, rather than
     * three more for the copy's modes, whose events the sink never files.
     */
    @Test
    void aCopyOfTheForcedCharmCutsNoHalf() throws IOException {
        Game game = confluenceBoard();
        TestBoard.inPlay(game, game.getPlayers().get(0), "Double Vision");

        ShardRun.Fork fork = ShardRun.forkedWithClauseHook(
                tempDir, new ShardRun.ForkRun(game, TestCaps.caps().manaCap(2000).probes(0).build(), 5L, confluenceIn(game)), STOCK_FORK);

        assertTrue(fork.wrote(), "the forced resolution observed something");
        List<String> forced = fork.records();
        assertEquals(3, forced.size(), forced.toString());
        for (String half : forced) {
            assertTrue(half.contains("\"option\":"), half);
        }
    }

    /** Grizzly Bears for the second player and Fiery Confluence in the first's hand, in play. */
    /**
     * A forced Kolaghan's Command's halves read the targets as the live
     * bracket reads them: each half's {@code targets_at_cast} is the hook's,
     * never null, every card it names is an entity of that half's board
     * (follow-up item 6), and its {@code targets} links are those refs, in
     * their order.
     */
    @Test
    void aForcedCharmsHalvesCarryTheirTargetsAsCast() throws Throwable {
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        TestBoard.onBattlefield(game, game.getPlayers().get(1), "Grizzly Bears");
        TestBoard.onBattlefield(game, game.getPlayers().get(1), "Ornithopter");
        Player caster = game.getPlayers().get(0);
        Card command = TestBoard.inHand(game, caster, "Kolaghan's Command");
        ShardRun.Fork fork = ShardRun.forkedWithClauseHook(
                tempDir, new ShardRun.ForkRun(game, TestCaps.caps().manaCap(2000).probes(0).build(), 7L, TestBoard.charmOf(command, caster)), STOCK_FORK);
        assertTrue(fork.wrote(), "the forced resolution observed something");

        for (String half : fork.records()) {
            Map<String, Object> state = RecordLines.asMap(RecordLines.parse(half).get("state"));
            Object atCast = RecordLines.asMap(state.get("refs")).get("targets_at_cast");
            assertNotNull(atCast, half);
            List<Object> ids = ((List<?>) state.get("entities")).stream()
                    .map(entity -> RecordLines.asMap(entity).get("id")).toList();
            for (Object ref : (List<?>) atCast) {
                if (!String.valueOf(ref).startsWith("P")) {
                    assertTrue(ids.contains(ref), ref + " is an entity: " + half);
                }
            }
            assertEquals(atCast, RecordAbilities.targetEnds(half), "its links are its refs: " + half);
        }
    }

    /**
     * Kolaghan's Command with a discard at the opponent and 2 damage at a
     * creature: each mode's half links its own mode's targets only, in the
     * order of its {@code refs.targets_at_cast}, indexed from 0 — the damage
     * half's one link is the creature at 0, never the discard's player too.
     */
    @Test
    void eachModesHalfLinksTheTargetsItsRefsList() throws Throwable {
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player caster = game.getPlayers().get(0);
        Player opponent = game.getPlayers().get(1);
        Card bears = TestBoard.inPlay(game, opponent, "Grizzly Bears");
        TestBoard.inHand(game, opponent, "Mountain");
        Card command = TestBoard.inHand(game, caster, "Kolaghan's Command");

        List<String> records = ShardRun.recordsWithClauseHook(tempDir, game, "to split the charm's modes", () -> {
            SpellAbility charm = TestBoard.charmOf(game.getAction().moveToStack(command, null), caster);
            List<AbilitySub> modes = TestBoard.chain(charm, 1, 3);
            modes.get(0).getTargets().add(opponent);
            modes.get(1).getTargets().add(bears);
            game.getStack().add(charm);
            game.getStack().resolveStack();
            TestBoard.priority(game);
            TestBoard.nextStep(game);
        });

        List<String> halves = records(records, "resolution");
        assertEquals(2, halves.size(), records.toString());
        for (String half : halves) {
            Object atCast = RecordLines.asMap(stateMap(half).get("refs")).get("targets_at_cast");
            assertEquals(atCast, RecordAbilities.targetEnds(half), half);
        }
        assertEquals(List.of(Refs.of(bears)), RecordAbilities.targetEnds(halves.get(1)), halves.get(1));
    }

    /**
     * Kolaghan's Command destroying an Ornithopter and dealing 2 damage to a
     * creature, both exiled before it resolved: it fizzles, and each mode's
     * empty half still links its own mode's target as cast, its refs' one.
     */
    @Test
    void aFizzledCharmsHalvesLinkTheTargetsTheirRefsList() throws Throwable {
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player caster = game.getPlayers().get(0);
        Player opponent = game.getPlayers().get(1);
        Card thopter = TestBoard.inPlay(game, opponent, "Ornithopter");
        Card bears = TestBoard.inPlay(game, opponent, "Grizzly Bears");
        Card command = TestBoard.inHand(game, caster, "Kolaghan's Command");

        List<String> records = ShardRun.recordsWithClauseHook(tempDir, game, "to split the charm's modes", () -> {
            SpellAbility charm = TestBoard.charmOf(game.getAction().moveToStack(command, null), caster);
            List<AbilitySub> modes = TestBoard.chain(charm, 2, 3);
            modes.get(0).getTargets().add(thopter);
            modes.get(1).getTargets().add(bears);
            game.getStack().add(charm);
            game.getAction().exile(thopter, null, null);
            game.getAction().exile(bears, null, null);
            game.getStack().resolveStack();
            TestBoard.priority(game);
            TestBoard.nextStep(game);
        });

        List<String> halves = records(records, "resolution");
        assertEquals(2, halves.size(), records.toString());
        assertEquals(List.of("L" + thopter.getId()), RecordAbilities.targetEnds(halves.get(0)), halves.get(0));
        assertEquals(List.of("L" + bears.getId()), RecordAbilities.targetEnds(halves.get(1)), halves.get(1));
        for (String half : halves) {
            Object atCast = RecordLines.asMap(stateMap(half).get("refs")).get("targets_at_cast");
            assertEquals(atCast, RecordAbilities.targetEnds(half), half);
        }
    }

    private static void assertModeClonesKeyUnderTheRoot(ProvenanceKey root, List<AbilitySub> clones) {
        assertNotNull(root);
        assertNull(root.option(), "the charm itself is the root line");
        assertEquals(root.withOption(0), ProvenanceResolver.resolve(clones.get(0)).key());
        assertEquals(root.withOption(2), ProvenanceResolver.resolve(clones.get(1)).key());
    }

    private static void assertModeStartOptions(List<AbilitySub> clones, List<Integer> options) {
        for (int i = 0; i < options.size(); i++) {
            assertEquals(options.get(i).intValue(), CharmModes.modeStartOf(clones.get(i)).option());
        }
    }

    private static void assertTheCostHalfAndTheOneLink(List<String> records) {
        String cost = records.get(0);
        String first = records.get(1);
        String second = records.get(2);
        assertTrue(cost.contains("\"moment\":\"activation\""), cost);
        assertFalse(cost.contains("\"option\""), "the cost half acts through the root: " + cost);

        String link = linkOf(cost);
        assertNotNull(link, cost);
        assertEquals(link, linkOf(first));
        assertEquals(link, linkOf(second));
    }

    private static void assertTheEffectHalvesCarryTheirOwnModes(List<String> records) {
        assertTheHalvesOptions(records);
        assertTheHalvesEvents(records);
        assertTheHalvesSnapshots(records);
    }

    private static void assertTheHalvesOptions(List<String> records) {
        String first = records.get(1);
        String second = records.get(2);
        assertEquals(0L, optionOf(first), first);
        assertEquals(2L, optionOf(second), second);
    }

    private static void assertTheHalvesEvents(List<String> records) {
        String first = records.get(1);
        String second = records.get(2);
        assertTrue(first.contains("damage_dealt") && !first.contains("keyword_change"),
                "the first half carries its own mode's events only: " + first);
        assertTrue(second.contains("keyword_change") && !second.contains("damage_dealt"),
                "the second half carries its own mode's events only: " + second);
    }

    private static void assertTheHalvesSnapshots(List<String> records) {
        String first = records.get(1);
        String second = records.get(2);
        assertTrue(first.contains("\"life\":20"), "the first snapshot predates the damage: " + first);
        assertTrue(second.contains("\"life\":16"),
                "the second snapshot shows the first mode's effect: " + second);
    }

    private static void assertTheEmptyFirstHalf(List<String> records) {
        assertEquals(0L, optionOf(records.get(1)), records.get(1));
        assertEquals(List.of(), eventTypes(records.get(1)), records.get(1));
        // An empty half is still the mode's: resolved, under the cast's link.
        assertEquals("resolved", RecordAbilities.outcomeOf(records.get(1)), records.get(1));
        assertEquals(linkOf(records.get(0)), linkOf(records.get(1)));
    }

    private static void assertTheKeywordSecondHalf(List<String> records) {
        assertEquals(linkOf(records.get(0)), linkOf(records.get(2)));
        assertEquals(2L, optionOf(records.get(2)), records.get(2));
        assertEquals(List.of("keyword_change"), eventTypes(records.get(2)), records.get(2));
    }

    private static void assertTheRootHalfHoldsBothModesEvents(List<String> records) {
        String effect = records.get(1);
        assertFalse(effect.contains("\"option\""), "the root line acts: " + effect);
        assertTrue(effect.contains("damage_dealt") && effect.contains("keyword_change"), effect);
    }

    private static void assertTheHalfSharesTheCostsLink(List<String> records) {
        String effect = records.get(1);
        assertNotNull(linkOf(effect), effect);
        assertEquals(linkOf(records.get(0)), linkOf(effect));
    }

    private static void assertAForcedHalfHasNoPartner(String record) {
        assertTrue(record.contains("\"interventional\":true"), record);
        assertFalse(record.contains("\"link_id\":\""), "a forced half has no partner: " + record);
    }

    private static void assertTheSpellsOwnUnsplitRecord(List<String> records) {
        String record = records.get(0);
        assertTrue(record.contains("\"trait_kind\":\"spell\""), record);
        assertFalse(record.contains("\"option\""), record);
    }

    private static void assertTheOneMoveIsTheBarbarians(List<String> records, Card barbarian) {
        String record = records.get(0);
        assertEquals(1, java.util.Collections.frequency(eventTypes(record), "zone_change"),
                "the spell's own arrival, and not the trigger's Treasure: " + record);
        assertTrue(record.contains("{\"type\":\"zone_change\",\"subjects\":[\"E"
                + barbarian.getId() + "\"]"), "the one move is the Barbarian's: " + record);
    }

    private static Map<String, Object> stateMap(String record) {
        return RecordLines.asMap(RecordLines.parse(record).get("state"));
    }

    private static Game confluenceBoard() {
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        TestBoard.onBattlefield(game, game.getPlayers().get(1), "Grizzly Bears");
        TestBoard.inHand(game, game.getPlayers().get(0), "Fiery Confluence");
        return game;
    }

    private static SpellAbility confluenceIn(Game game) {
        Player caster = game.getPlayers().get(0);
        return TestBoard.charmOf(caster.getCardsIn(ZoneType.Hand).get(0), caster);
    }

    /**
     * A fork forcing a creature spell resolves the creature's own modal
     * enters trigger too, on the same host card. Those modes belong to the
     * trigger's line, not the spell's: split under the spell's key they would
     * name {@code spell[0]} with an option, a key no sidecar line carries.
     * Nor do its events join the spell's record: live gives the trigger a
     * record of its own.
     */
    @Test
    void aForkedSpellIsNotSplitByItsOwnTriggersModes() throws IOException {
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player caster = game.getPlayers().get(0);
        Card barbarian = TestBoard.inHand(game, caster, "Plundering Barbarian");
        SpellAbility creatureSpell = barbarian.getFirstSpellAbility();
        assertNotNull(creatureSpell);
        creatureSpell.setActivatingPlayer(caster);
        CollectionCaps caps = TestCaps.caps().manaCap(2000).probes(0).build();

        ShardRun.Fork fork = ShardRun.forkedWithClauseHook(
                tempDir, new ShardRun.ForkRun(game, caps, 5L, creatureSpell), STOCK_FORK);

        assertTrue(fork.wrote(), "the forced resolution observed something");
        List<String> records = fork.records();
        assertEquals(1, records.size(), records.toString());
        assertTheSpellsOwnUnsplitRecord(records);
        assertTheOneMoveIsTheBarbarians(records, barbarian);
    }

    /** A mode of some other resolution cannot cut the open bracket. */
    @Test
    void anotherCharmsModeDoesNotCutTheOpenBracket() throws Throwable {
        Game game = TestBoard.twoPlayerGame(PhaseType.MAIN1);
        SpellAbility charm = charmOf(game, game.getPlayers().get(0), "Boros Charm");
        SpellAbility other = charmOf(game, game.getPlayers().get(1), "Boros Charm");
        List<AbilitySub> otherClones = TestBoard.chain(other, 1);

        List<String> records = ShardRun.records(tempDir, game, (bracket, collectors) -> {
            bracket.beginBracket(charm);
            collectors.clauses().clauseHandler().invoke(null, HookShapes.clauseResolving(), new Object[]{otherClones.get(0)});
            bracket.endBracket(charm.getId(), false);
            bracket.onNextAction();
        });

        assertEquals(2, records.size(), records.toString());
        assertFalse(records.get(1).contains("\"option\""), records.get(1));
    }
}
