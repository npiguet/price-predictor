package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.ai.simulation.GameCopier;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CounterEnumType;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The fork fidelity audit: a copy compared with the game it came from on
 * everything a record's state says, before anything in the copy is changed.
 */
@ExtendWith(ForgeExtension.class)
class ForkFidelityTest {

    private static Game board() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Player opponent = live.getPlayers().get(1);
        TestBoard.inPlay(live, you, "Grizzly Bears").addCounterInternal(
                CounterEnumType.P1P1, 2, you, false, null, java.util.Map.of());
        TestBoard.inPlay(live, you, "Forest").tap(true, null, null);
        TestBoard.inPlay(live, opponent, "Serra Angel");
        TestBoard.inHand(live, you, "Lightning Bolt");
        TestBoard.inGraveyard(live, opponent, "Giant Growth");
        live.getAction().checkStaticAbilities();
        return live;
    }

    @Test
    void aFaithfulCopyDiffersInNothing() {
        Game live = board();
        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * After combat: a creature attacked, another blocked it, damage was
     * dealt and a creature died. The copy carries the turn's combat and zone
     * history: its creatures have attacked or blocked, damage links them and
     * a creature has died this turn.
     */
    @Test
    void aCopyTakenAfterCombatKeepsTheTurnsHistory() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN2);
        Player you = live.getPlayers().get(0);
        Player opponent = live.getPlayers().get(1);
        Card attacker = TestBoard.inPlay(live, you, "Hill Giant");
        Card blocker = TestBoard.inPlay(live, opponent, "Grizzly Bears");
        Card chump = TestBoard.inPlay(live, opponent, "Llanowar Elves");
        attacker.getDamageHistory().setCreatureAttackedThisCombat(opponent, 0);
        blocker.addBlockedThisTurn(attacker);
        attacker.addBlockedByThisTurn(blocker);
        attacker.getDamageHistory().registerDamage(1, true, attacker, blocker, new java.util.HashMap<>());
        live.getAction().moveTo(forge.game.zone.ZoneType.Graveyard, chump, null, null);
        assertEquals(1, live.getLeftBattlefieldThisTurn().size(), "the chump blocker did not leave");

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * The monarch is a command-zone effect card holding the designation's
     * triggers; the copy's effect card came out with no lines and no colour.
     */
    @Test
    void aCopyKeepsTheMonarchsEffectCard() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN2);
        live.getAction().becomeMonarch(live.getPlayers().get(0), null);

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * An effect card a resolved spell left in the command zone names that
     * spell's line through the ability that made it. The copier set an
     * effect's source only on battlefield cards, so the copy's effect card
     * named no line and nothing it was created by.
     */
    @Test
    void aCopyKeepsWhatMadeAnEffectCard() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN2);
        Player you = live.getPlayers().get(0);
        forge.game.spellability.SpellAbility spell =
                TestBoard.inGraveyard(live, you, "Giant Growth").getFirstSpellAbility();
        spell.setActivatingPlayer(you);
        Card effect = forge.game.ability.SpellAbilityEffect.createEffect(
                spell, you, "Giant Growth's Effect", null);
        live.getAction().moveTo(forge.game.zone.ZoneType.Command, effect, spell, null);

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * Sewer Plague's perpetual -2/-2 and upkeep trigger on a creature since
     * returned to its owner's hand: the copier rebuilt the card in hand from
     * its rules, so the copy's pt_boosts and lines lacked them.
     */
    @Test
    void aCopyKeepsAPerpetualChangeOffTheBattlefield() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Player opponent = live.getPlayers().get(1);
        Card bears = TestBoard.inPlay(live, opponent, "Grizzly Bears");
        TestBoard.cast(live, TestBoard.inHand(live, you, "Sewer Plague"), you, bears);
        live.getStack().resolveStack();
        live.getAction().moveTo(forge.game.zone.ZoneType.Hand, live.getCardState(bears), null, null);

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * A player at max speed: the speed effect card shows its back face, Max
     * Speed!, its trigger on the front. The copy showed its front, with no
     * trigger.
     */
    @Test
    void aCopyKeepsTheSpeedEffectCardsFace() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        for (int i = 0; i < 4; i++) {
            live.getPlayers().get(0).increaseSpeed();
        }

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /** A player's keyword from a static (Leyline of Sanctity's hexproof) and its Keyword Effects card. */
    @Test
    void aCopyKeepsAPlayersKeywordFromAStatic() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        TestBoard.inPlay(live, live.getPlayers().get(0), "Leyline of Sanctity");
        live.getAction().checkStateEffects(true);

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * A player's keyword from a resolved spell (Veil of Summer's hexproof
     * from blue and black, until end of turn) and its Keyword Effects card.
     */
    @Test
    void aCopyKeepsAPlayersKeywordFromAResolvedSpell() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Card veil = TestBoard.inHand(live, you, "Veil of Summer");
        Card onStack = live.getAction().moveToStack(veil, null);
        TestBoard.castAndResolve(live, TestBoard.spellOf(onStack, you));
        assertTrue(you.getKeywords().toString().contains("Hexproof"), you.getKeywords().toString());

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
        assertEquals(you.getKeywords().toString(), fork.getPlayer(you.getId()).getKeywords().toString());
    }

    /**
     * Spell Queller exiled a spell from the stack and remembers it as the
     * stack's card, which names nothing that exiled it: the live snapshot
     * wrote the one link twice, keyed to Spell Queller's line and plain, the
     * copy's, holding the exiled card, once.
     */
    @Test
    void aCopyKeepsWhatSpellQuellerExiled() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Player opponent = live.getPlayers().get(1);
        forge.game.spellability.SpellAbility shock =
                TestBoard.cast(live, TestBoard.inHand(live, opponent, "Shock"), opponent, you);
        Card queller = TestBoard.inPlay(live, you, "Spell Queller");
        forge.game.spellability.SpellAbility exile = queller.getTriggers().iterator().next().ensureAbility();
        exile.setActivatingPlayer(you);
        exile.resetTargets();
        exile.getTargets().add(shock);
        live.getStack().add(exile);
        live.getStack().resolveStack();
        live.getAction().checkStateEffects(true);
        assertEquals(1, live.getCardsIn(forge.game.zone.ZoneType.Exile).size(), "Shock was not exiled");

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * Light Up the Stage cast for its mana cost: its effect card names the
     * card's spell line, in the copy as live. A copy of the cast bound to the
     * copy's card, in no list of the card's, keyed nothing.
     */
    @Test
    void aCopyKeepsTheSpellThatMadeAnEffect() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        for (int i = 0; i < 3; i++) {
            live.getAction().moveToLibrary(TestBoard.card(live, you, "Mountain"), null, null);
        }
        Card onStack = live.getAction().moveToStack(TestBoard.inHand(live, you, "Light Up the Stage"), null);
        TestBoard.castAndResolve(live, TestBoard.spellOf(onStack, you));
        Card effect = live.getCardsIn(forge.game.zone.ZoneType.Command).get(0);

        GameCopier copier = new GameCopier(live);
        Game fork = copier.makeCopy();
        forge.game.spellability.SpellAbility forkSource = fork.getCardState(effect).getEffectSourceAbility();
        String why = "live " + ProvenanceResolver.resolve(effect.getEffectSourceAbility())
                + "; fork " + ProvenanceResolver.resolve(forkSource);

        assertEquals(List.of(), ForkFidelity.differences(live, fork), why);
    }

    /**
     * Moment's Peace cast through flashback: its effect card names the
     * flashback line, in the copy as live; mapped by its place, the copy's
     * named the card's own spell line.
     */
    @Test
    void aCopyKeepsTheFlashbackCastThatMadeAnEffect() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Card peace = TestBoard.inGraveyard(live, you, "Moment's Peace");
        forge.game.spellability.SpellAbility flashback = forge.game.GameActionUtil.getAlternativeCosts(
                peace.getFirstSpellAbility(), you, false).stream()
                .filter(forge.game.spellability.SpellAbility::isFlashback).findFirst().orElseThrow();
        flashback.setActivatingPlayer(you);
        flashback.setHostCard(live.getAction().moveToStack(peace, flashback));
        TestBoard.castAndResolve(live, flashback);
        Card effect = live.getCardsIn(forge.game.zone.ZoneType.Command).get(0);

        GameCopier copier = new GameCopier(live);
        Game fork = copier.makeCopy();
        forge.game.spellability.SpellAbility forkSource = fork.getCardState(effect).getEffectSourceAbility();
        String why = "live " + ProvenanceResolver.resolve(effect.getEffectSourceAbility())
                + "; fork " + ProvenanceResolver.resolve(forkSource);

        assertEquals(List.of(), ForkFidelity.differences(live, fork), why);
    }

    /**
     * Encircling Fissure cast for its mana cost: its effect card keeps the
     * replacement line's key and its link to the card, in the copy as live.
     */
    @Test
    void aCopyKeepsTheReplacementLineOfAnEffectMadeByAPlainCast() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Card onStack = live.getAction().moveToStack(TestBoard.inHand(live, you, "Encircling Fissure"), null);
        forge.game.spellability.SpellAbility spell = TestBoard.spellOf(onStack, you);
        spell.resetTargets();
        spell.getTargets().add(live.getPlayers().get(1));
        TestBoard.castAndResolve(live, spell);

        assertEquals(List.of(), differencesAfterACopy(live));
    }

    /**
     * Encircling Fissure cast with Awaken, a spell its keyword built: its
     * effect card keys its replacement line to that spell (the keyword's key
     * with the spell it built), in the copy as live.
     */
    @Disabled("needs the n04b branch's Forge, installed after the round")
    @Test
    void aCopyKeepsTheReplacementLineOfAnEffectMadeByAnAwakenCast() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Card land = TestBoard.inPlay(live, you, "Forest");
        Card fissure = TestBoard.inHand(live, you, "Encircling Fissure");
        forge.game.spellability.SpellAbility awaken = fissure.getSpellAbilities().stream()
                .filter(sa -> sa.getAlternativeCost() == forge.game.spellability.AlternativeCost.Awaken)
                .findFirst().orElseThrow();
        awaken.setActivatingPlayer(you);
        awaken.setHostCard(live.getAction().moveToStack(fissure, awaken));
        awaken.resetTargets();
        awaken.getTargets().add(live.getPlayers().get(1));
        forge.game.spellability.SpellAbility counters = awaken.getSubAbility();
        counters.resetTargets();
        counters.getTargets().add(land);
        TestBoard.castAndResolve(live, awaken);

        assertEquals(List.of(), differencesAfterACopy(live));
    }

    /** What a copy of {@code live} differs from it in, with the keys the command zone's effect names. */
    private static List<String> differencesAfterACopy(Game live) {
        Game fork = new GameCopier(live).makeCopy();
        Card effect = live.getCardsIn(forge.game.zone.ZoneType.Command).get(0);
        String why = "live " + ProvenanceResolver.resolve(effect.getEffectSourceAbility()) + "; fork "
                + ProvenanceResolver.resolve(fork.getCardState(effect).getEffectSourceAbility());
        List<String> differences = ForkFidelity.differences(live, fork);
        return differences.isEmpty() ? differences : java.util.stream.Stream.concat(
                java.util.stream.Stream.of(why), differences.stream()).toList();
    }

    /** "Target creature blocks this turn if able": the requirement survives the copy. */
    @Test
    void aCopyKeepsACreaturesRequirementToBlock() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Card attacker = TestBoard.inPlay(live, live.getPlayers().get(0), "Hill Giant");
        Card blocker = TestBoard.inPlay(live, live.getPlayers().get(1), "Grizzly Bears");
        blocker.addMustBlockCard(live.getNextTimestamp(), attacker);

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * Bloom Tender ("for each colour among permanents you control") after the
     * opponent's AI listed every battlefield's abilities as its own
     * candidates: the live ability's activating player was the opponent, the
     * copy's none, so the live production counted the opponent's colours and
     * the copy's its controller's.
     */
    @Test
    void aCopyAgreesOnWhatAManaAbilityReadingTheBoardMakes() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Player opponent = live.getPlayers().get(1);
        TestBoard.inPlay(live, you, "Bloom Tender");
        TestBoard.inPlay(live, you, "Walking Corpse");
        TestBoard.inPlay(live, opponent, "Serra Angel");
        forge.ai.ComputerUtilAbility.getSpellAbilities(
                forge.ai.ComputerUtilAbility.getAvailableCards(live, opponent), opponent);

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
    }

    /**
     * Mage-Ring Network's storage ability ("remove X storage counters") after
     * an earlier activation or AI evaluation left X = 3 on the live ability,
     * with one counter on the land: read as left, the live ability could not
     * pay its cost and counted no colourless, while the copy's ability,
     * rebuilt with no X, counted one. Production reads no leftover X, and
     * leaves the live ability's X as it found it.
     */
    @Test
    void aCopyAgreesOnWhatAManaAbilityWithALeftoverXMakes() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Player you = live.getPlayers().get(0);
        Card network = TestBoard.inPlay(live, you, "Mage-Ring Network");
        network.addCounterInternal(CounterEnumType.STORAGE, 1, you, false, null, java.util.Map.of());
        forge.game.spellability.SpellAbility storage = network.getManaAbilities().stream()
                .filter(ability -> ability.getPayCosts().hasSpecificCostType(
                        forge.game.cost.CostRemoveCounter.class))
                .findFirst().orElseThrow();
        storage.setXManaCostPaid(3);

        Game fork = new GameCopier(live).makeCopy();

        assertEquals(List.of(), ForkFidelity.differences(live, fork));
        assertEquals(3, storage.getXManaCostPaid(), "the live ability's X was not put back");
    }

    @Test
    void aCopyThatDiffersIsNamedByEntityAndField() {
        Game live = board();
        GameCopier copier = new GameCopier(live);
        Game fork = copier.makeCopy();
        Card angel = live.getCardsIn(forge.game.zone.ZoneType.Battlefield).stream()
                .filter(card -> card.getName().equals("Serra Angel")).findFirst().orElseThrow();
        copier.find(angel).tap(true, null, null);

        List<String> differences = ForkFidelity.differences(live, fork);

        assertTrue(differences.stream().anyMatch(line -> line.startsWith(
                "entity " + Refs.of(angel) + " (Serra Angel).tapped: live=false fork=true")),
                differences.toString());
    }

    @Test
    void aPlayerThatDiffersIsNamedByField() {
        Game live = board();
        GameCopier copier = new GameCopier(live);
        Game fork = copier.makeCopy();
        Player you = live.getPlayers().get(0);
        ((Player) copier.find(you)).setLife(13, null);

        List<String> differences = ForkFidelity.differences(live, fork);

        assertTrue(differences.contains("player " + Refs.of(you) + ".life: live=20 fork=13"),
                differences.toString());
    }

    // ── keyword and ability lists compare as multisets ──────────────────

    private static final String BUSHIDO_LINE = "{\"keys\":[],\"kind\":\"keyword\",\"granted\":true,"
            + "\"fragment\":\"Bushido:1\"}";
    private static final String FLYING_LINE = "{\"keys\":[{\"script_file\":\"cardsfolder/s/serra_angel.txt\","
            + "\"face\":0,\"trait_kind\":\"keyword\",\"index_within_kind\":0}],\"kind\":\"keyword\","
            + "\"granted\":false,\"fragment\":\"Flying\"}";

    private static String entity(String keywords, String lines, String blocking) {
        return "[{\"id\":\"E7\",\"name\":\"Samurai\",\"combat\":{\"blocking\":" + blocking + "},"
                + "\"granted_temporary\":{\"keywords\":" + keywords + ",\"abilities\":[]},"
                + "\"lines\":" + lines + "}]";
    }

    /** Keywords and lines in another order are the same entity: order never matters. */
    @Test
    void keywordsAndLinesInAnotherOrderCompareEqual() {
        String live = entity("[\"bushido:1\",\"flying\"]", "[" + BUSHIDO_LINE + "," + FLYING_LINE + "]",
                "[\"E1\",\"E2\"]");
        String fork = entity("[\"flying\",\"bushido:1\"]", "[" + FLYING_LINE + "," + BUSHIDO_LINE + "]",
                "[\"E1\",\"E2\"]");

        assertEquals(List.of(), ForkFidelity.differencesById(new ForkFidelity.Section("entity", live, fork)));
    }

    /** A keyword that stacks, granted twice in one and once in the other, differs. */
    @Test
    void aRepeatedKeywordDiffers() {
        String lines = "[" + BUSHIDO_LINE + "]";
        String live = entity("[\"bushido:1\",\"bushido:1\",\"flying\"]", lines, "[]");
        String fork = entity("[\"flying\",\"bushido:1\"]", lines, "[]");
        String twice = entity("[]", "[" + BUSHIDO_LINE + "," + BUSHIDO_LINE + "]", "[]");
        String once = entity("[]", "[" + BUSHIDO_LINE + "]", "[]");

        List<String> keywords = ForkFidelity.differencesById(new ForkFidelity.Section("entity", live, fork));
        List<String> repeatedLine = ForkFidelity.differencesById(new ForkFidelity.Section("entity", twice, once));

        assertEquals(1, keywords.size(), keywords.toString());
        assertTrue(keywords.get(0).startsWith("entity E7 (Samurai).granted_temporary: "), keywords.toString());
        assertEquals(1, repeatedLine.size(), repeatedLine.toString());
        assertTrue(repeatedLine.get(0).startsWith("entity E7 (Samurai).lines: "), repeatedLine.toString());
    }

    /** Every other list keeps its order: the creatures blocked in another order differ. */
    @Test
    void anyOtherListStillComparesInOrder() {
        String lines = "[" + FLYING_LINE + "]";
        String live = entity("[]", lines, "[\"E1\",\"E2\"]");
        String fork = entity("[]", lines, "[\"E2\",\"E1\"]");

        List<String> differences = ForkFidelity.differencesById(new ForkFidelity.Section("entity", live, fork));

        assertEquals(1, differences.size(), differences.toString());
        assertTrue(differences.get(0).startsWith("entity E7 (Samurai).combat: "), differences.toString());
    }

    // ── the copier's own report and mapper ──────────────────────────────

    /**
     * The fidelity line names the kinds of reference the copier could not
     * map, with their counts, and only those: a faithful copy that dropped
     * nothing reports nothing.
     */
    @Test
    void theFidelityLineNamesWhatTheCopierDropped() {
        Game live = board();
        java.util.Map<GameCopier.NoCounterpart, Integer> tally =
                new java.util.EnumMap<>(GameCopier.NoCounterpart.class);
        tally.put(GameCopier.NoCounterpart.LINK, 2);
        tally.put(GameCopier.NoCounterpart.COMMAND, 0);

        String line = ForkFidelity.line(live, 0, tally);

        assertTrue(line != null && line.endsWith(", no counterpart {LINK=2}"), line);
        assertEquals(null, ForkFidelity.line(live, 0, java.util.Map.of()));
    }

    /** A copy that differs in nothing but its drops prints under a prefix of its own, not the fidelity one. */
    @Test
    void aDropOnlyCopyPrintsUnderItsOwnPrefix() {
        Game live = board();
        java.util.Map<GameCopier.NoCounterpart, Integer> tally =
                new java.util.EnumMap<>(GameCopier.NoCounterpart.class);
        tally.put(GameCopier.NoCounterpart.ACTIVATION, 3);

        String dropOnly = ForkFidelity.line(live, 0, tally);
        String differing = ForkFidelity.line(live, 2, tally);

        assertTrue(dropOnly.startsWith("Effect records: fork copy dropped: phase "), dropOnly);
        assertTrue(dropOnly.endsWith(", no counterpart {ACTIVATION=3}"), dropOnly);
        assertTrue(differing.startsWith("Effect records: fork fidelity: 2 difference(s), phase "), differing);
        assertTrue(differing.endsWith(", no counterpart {ACTIVATION=3}"), differing);
    }

    /** Two entities sharing an id (the 506.4c placeholders' -1) are both compared, in order. */
    @Test
    void twoEntitiesSharingAnIdAreBothCompared() {
        String live = "[{\"id\":\"-1\",\"name\":\"A\",\"tapped\":false},"
                + "{\"id\":\"-1\",\"name\":\"B\",\"tapped\":false}]";
        String same = live;
        String second = "[{\"id\":\"-1\",\"name\":\"A\",\"tapped\":false},"
                + "{\"id\":\"-1\",\"name\":\"B\",\"tapped\":true}]";
        String one = "[{\"id\":\"-1\",\"name\":\"A\",\"tapped\":false}]";

        assertEquals(List.of(), ForkFidelity.differencesById(new ForkFidelity.Section("entity", live, same)));
        List<String> changed = ForkFidelity.differencesById(new ForkFidelity.Section("entity", live, second));
        assertEquals(1, changed.size(), changed.toString());
        assertTrue(changed.get(0).contains(".tapped: live=false fork=true"), changed.toString());
        List<String> missing = ForkFidelity.differencesById(new ForkFidelity.Section("entity", live, one));
        assertEquals(1, missing.size(), missing.toString());
        assertTrue(missing.get(0).endsWith(": only in live"), missing.toString());
    }

    /** What the copier left out is listed after the differences, one line per example, kind first. */
    @Test
    void theReportListsExamplesOfWhatTheCopierLeftOut() {
        java.util.Map<GameCopier.NoCounterpart, List<String>> examples =
                new java.util.EnumMap<>(GameCopier.NoCounterpart.class);
        examples.put(GameCopier.NoCounterpart.COMMAND, List.of("PumpEffect$1: no counterpart for Token (7)"));
        examples.put(GameCopier.NoCounterpart.ACTIVATION, List.of("Bike (3) crew", "Bike (3) saddle"));
        examples.put(GameCopier.NoCounterpart.LINK, List.of());

        assertEquals(List.of(
                "no counterpart ACTIVATION: Bike (3) crew",
                "no counterpart ACTIVATION: Bike (3) saddle",
                "no counterpart COMMAND: PumpEffect$1: no counterpart for Token (7)"),
                ForkFidelity.exampleLines(examples));
        assertEquals(List.of(), ForkFidelity.exampleLines(null));
    }

    /** A live ability maps into the copy through the copier's own mapper, onto the copy's card. */
    @Test
    void aLiveAbilityMapsOntoItsCopysCard() {
        Game live = board();
        Card bolt = live.getPlayers().get(0).getCardsIn(forge.game.zone.ZoneType.Hand).get(0);
        GameCopier copier = new GameCopier(live);
        Game fork = copier.makeCopy();

        forge.game.spellability.SpellAbility mapped =
                Forks.mappedAbility(copier, bolt.getFirstSpellAbility());

        assertTrue(mapped != null, "the Bolt's spell has a counterpart");
        assertTrue(mapped.getHostCard().getGame() == fork, "on the copy's card");
        assertEquals(bolt.getId(), mapped.getHostCard().getId());
        assertEquals(bolt.getFirstSpellAbility().getDescription(), mapped.getDescription());
    }
}
