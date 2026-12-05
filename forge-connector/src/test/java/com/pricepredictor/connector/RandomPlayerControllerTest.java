package com.pricepredictor.connector;

import com.pricepredictor.connector.effects.CollectionCaps;
import com.pricepredictor.connector.effects.TestCaps;
import com.pricepredictor.connector.effects.GameRecording;
import com.pricepredictor.connector.effects.GameRecordingRequest;
import com.pricepredictor.connector.effects.RecordShardWriter;
import com.pricepredictor.connector.effects.ShardId;
import com.pricepredictor.connector.effects.Refs;
import com.pricepredictor.connector.effects.TestBoard;
import forge.ai.LobbyPlayerAi;
import forge.ai.simulation.GameCopier;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The random player's decision points, on scripted boards (Feature 025 story 3
 * scenarios 1–5 and 15–18).
 *
 * <p>Each board is a real two-player game with real cards in real zones,
 * built the way {@code CopiedTokenProvenanceTest} builds its board, and the
 * player is the controller {@link RandomPlayerLobbyPlayer} installs when the game
 * creates its players — the installation under test, not a stand-in for it.
 * {@code P} is one throughout, so every decision point draws and the
 * question is what the draw does; the gate itself is a coin, and the
 * share-of-matches test reads it off the match-level draw instead.
 */
@ExtendWith(ForgeExtension.class)
class RandomPlayerControllerTest {

    @TempDir
    Path tempDir;

    /** A game whose player A is the random player, in {@code phase} on A's turn. */
    private static Game gameWithRandomPlayerA(PhaseType phase, double probability, long seed) {
        return TestBoard.twoPlayerGame(phase,
                new RandomPlayerLobbyPlayer("a", probability, new Random(seed)),
                new LobbyPlayerAi("b", null));
    }

    private static RandomPlayerController randomPlayerOf(Game game) {
        return GamePlayer.randomPlayerOf(game).orElseThrow(
                () -> new AssertionError("the lobby player installs the controller"));
    }

    /**
     * Player A holding Pacifism, whose one legal target is A's own creature.
     *
     * <p>The AI never enchants its own creature with it, so on this board a
     * Pacifism chosen is a random draw's choice and anything else is the AI's.
     */
    private static Card pacifismWithOnlyAnOwnTarget(Game game, Player a) {
        TestBoard.inPlay(game, a, "Plains");
        TestBoard.inPlay(game, a, "Plains");
        TestBoard.inPlay(game, a, "Grizzly Bears");
        return TestBoard.inHand(game, a, "Pacifism");
    }

    /** Whether {@code chosen} plays a card named {@code name}. */
    private static boolean plays(List<SpellAbility> chosen, String name) {
        return chosen != null && chosen.stream()
                .anyMatch(sa -> name.equals(sa.getHostCard().getName()));
    }

    // ── the play decision ───────────────────────────────────────────────

    /** Scenario 3: a player whose only playable abilities are mana abilities passes. */
    @Test
    void aRandomPlayerWithOnlyManaAbilitiesPlayablePasses() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, 1L);
        Player a = game.getPlayers().get(0);
        TestBoard.inPlay(game, a, "Forest");
        TestBoard.inPlay(game, a, "Forest");
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        randomPlayer.attach(game, null, null);

        assertNull(randomPlayer.chooseSpellAbilityToPlay(), "nothing but mana to play: pass");
    }

    /**
     * Scenario 3 and the one-option edge case: the single playable spell is
     * taken, though it is one the AI would pass on.
     */
    @Test
    void aSingleLegalOptionIsTaken() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, 1L);
        Player a = game.getPlayers().get(0);
        Card pacifism = pacifismWithOnlyAnOwnTarget(game, a);
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        randomPlayer.attach(game, null, null);

        List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();

        assertNotNull(chosen, "a random draw never passes while anything is playable");
        assertEquals(1, chosen.size());
        assertEquals(pacifism, chosen.get(0).getHostCard());
    }

    /**
     * Scenario 15's first half, end to end: the drawn play is cast with the
     * AI paying its mana, and lands on the stack.
     */
    @Test
    void aRandomlyDrawnSpellIsCastOntoTheStack() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, 1L);
        Player a = game.getPlayers().get(0);
        TestBoard.inPlay(game, a, "Forest");
        TestBoard.inPlay(game, a, "Forest");
        TestBoard.inHand(game, a, "Grizzly Bears");
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        randomPlayer.attach(game, null, null);

        SpellAbility bears = randomPlayer.chooseSpellAbilityToPlay().get(0);
        assertTrue(randomPlayer.playChosenSpellAbility(bears));

        assertEquals(1, game.getStack().size(), "the spell is on the stack");
        assertTrue(a.getCardsIn(ZoneType.Hand).isEmpty(), "and no longer in hand");
        // Cast as the engine casts: its mana paid, and it resolves.
        assertTrue(a.getCardsIn(ZoneType.Battlefield).stream()
                .filter(card -> card.getName().equals("Forest")).allMatch(Card::isTapped),
                "the two Forests paid for it");
        game.getStack().resolveStack();
        assertTrue(a.getCardsIn(ZoneType.Battlefield).stream()
                .anyMatch(card -> card.getName().equals("Grizzly Bears")), "the bears resolved");
    }

    /**
     * What the player drew resolves: Arc Lightning, its 3 damage divided
     * among the targets drawn, deals all of it, where an undivided draw would throw
     * at resolution and lose the match.
     */
    @Test
    void aDividedSpellTheRandomPlayerDrewResolves() {
        for (long seed = 1; seed <= 5; seed++) {
            Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, seed);
            Player a = game.getPlayers().get(0);
            Player b = game.getPlayers().get(1);
            for (int i = 0; i < 3; i++) {
                TestBoard.inPlay(game, a, "Mountain");
            }
            TestBoard.inPlay(game, b, "Craw Wurm");
            TestBoard.inHand(game, a, "Arc Lightning");
            RandomPlayerController randomPlayer = randomPlayerOf(game);
            randomPlayer.attach(game, null, null);
            int life = a.getLife() + b.getLife();

            SpellAbility arc = randomPlayer.chooseSpellAbilityToPlay().get(0);
            assertTrue(randomPlayer.playChosenSpellAbility(arc), "seed " + seed);
            game.getStack().resolveStack();

            Card wurm = b.getCardsIn(ZoneType.Battlefield).stream()
                    .filter(c -> c.getName().equals("Craw Wurm")).findFirst().orElseThrow();
            int dealt = life - a.getLife() - b.getLife() + wurm.getDamage();
            assertEquals(3, dealt, "seed " + seed + ": all three damage was dealt");
        }
    }

    /**
     * The player never strands a card in the stack zone: Fireball with
     * two Mountains against three creatures costs {1} more per target past
     * the first, which the rules-only affordability does not see. The AI's
     * payment is asked before the card moves, so a draw it cannot pay is
     * redrawn, never cast and left in the stack zone with an empty stack.
     */
    @Test
    void theRandomPlayerNeverStrandsACardInTheStackZone() {
        for (long seed = 1; seed <= 6; seed++) {
            Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, seed);
            Player a = game.getPlayers().get(0);
            Player b = game.getPlayers().get(1);
            TestBoard.inPlay(game, a, "Mountain");
            TestBoard.inPlay(game, a, "Mountain");
            for (String name : List.of("Grizzly Bears", "Hill Giant", "Gray Ogre")) {
                TestBoard.inPlay(game, b, name);
            }
            TestBoard.inHand(game, a, "Fireball");
            RandomPlayerController randomPlayer = randomPlayerOf(game);
            randomPlayer.attach(game, null, null);
            java.io.PrintStream out = System.out;
            java.io.ByteArrayOutputStream printed = new java.io.ByteArrayOutputStream();

            List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
            System.setOut(new java.io.PrintStream(printed, true));
            try {
                if (chosen != null) {
                    randomPlayer.playChosenSpellAbility(chosen.get(0));
                }
            } finally {
                System.setOut(out);
            }

            assertFalse(printed.toString().contains("random player failed to play"),
                    "seed " + seed + ": " + printed);
            assertTrue(!game.getStack().isEmpty() || game.getCardsIn(ZoneType.Stack).isEmpty(),
                    "seed " + seed + ": a card in the stack zone with an empty stack");
        }
    }

    /**
     * A divided X the player draws is announced before the targets (601.2b,
     * 601.2c): Rolling Thunder deals exactly the X paid, every target at
     * least one, where targets drawn before X shared an amount of zero.
     */
    @Test
    void aDividedXTheRandomPlayerDrewDealsItsX() {
        java.util.Set<Integer> xs = new java.util.TreeSet<>();
        for (long seed = 1; seed <= 10; seed++) {
            Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, seed);
            Player a = game.getPlayers().get(0);
            Player b = game.getPlayers().get(1);
            for (int i = 0; i < 7; i++) {
                TestBoard.inPlay(game, a, "Mountain");
            }
            TestBoard.inPlay(game, b, "Darksteel Colossus");
            TestBoard.inHand(game, a, "Rolling Thunder");
            RandomPlayerController randomPlayer = randomPlayerOf(game);
            randomPlayer.attach(game, null, null);
            int life = a.getLife() + b.getLife();

            SpellAbility thunder = randomPlayer.chooseSpellAbilityToPlay().get(0);
            assertTrue(randomPlayer.playChosenSpellAbility(thunder), "seed " + seed);
            int x = thunder.getXManaCostPaid() == null ? 0 : thunder.getXManaCostPaid();
            for (Object target : thunder.getTargets().getTargetEntities()) {
                assertTrue(thunder.getDividedValue((forge.game.GameObject) target) >= 1,
                        "seed " + seed + ": every target takes at least one");
            }
            game.getStack().resolveStack();

            int dealt = life - a.getLife() - b.getLife();
            for (Card card : b.getCardsIn(ZoneType.Battlefield)) {
                dealt += card.getDamage();
            }
            assertEquals(x, dealt, "seed " + seed + ": the damage dealt is the X paid");
            xs.add(x);
        }
        assertTrue(xs.stream().anyMatch(x -> x > 0), "some draw paid an X: " + xs);
    }

    /**
     * Scenario 18: holding a playable land with the drop unused, the player
     * makes no draw and the AI decides; once the drop is used, it draws.
     */
    @Test
    void landFirstThenTheDraw() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, 1L);
        Player a = game.getPlayers().get(0);
        pacifismWithOnlyAnOwnTarget(game, a);
        Card land = TestBoard.inHand(game, a, "Plains");
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        randomPlayer.attach(game, null, null);

        // A draw never picks a land, so a land played is the AI deciding.
        List<SpellAbility> first = randomPlayer.chooseSpellAbilityToPlay();
        assertNotNull(first, "no draw while a land drop is open: the AI plays the land");
        assertTrue(first.get(0).isLandAbility(), first.toString());
        assertEquals(land, first.get(0).getHostCard());

        a.playLand(land, null);
        assertEquals(1, a.getLandsPlayedThisTurn());

        List<SpellAbility> second = randomPlayer.chooseSpellAbilityToPlay();
        assertTrue(plays(second, "Pacifism"), "the drop is used: the draw is made, " + second);
    }

    /** Scenario 2's other branch: a draw that fails leaves the decision to the AI. */
    @Test
    void aFailedDrawLeavesThePlayToTheAi() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 0.0, 1L);
        Player a = game.getPlayers().get(0);
        pacifismWithOnlyAnOwnTarget(game, a);
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        randomPlayer.attach(game, null, null);

        for (int i = 0; i < 20; i++) {
            List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
            assertFalse(plays(chosen, "Pacifism"), "P = 0 never draws: " + chosen);
        }
    }

    /**
     * Scenario 15's last clause: a randomly drawn play whose draws keep
     * failing is abandoned and the play draw repeats over the rest. Fiery
     * Intervention is playable by every check the candidate filter makes —
     * the charm itself targets nothing — but on a board with no creature and
     * no artifact neither of its modes has a target, so every mode draw
     * fails; Shock always has one. Whichever the first draw picks, Shock is
     * what reaches the stack.
     */
    @Test
    void aPlayThatCannotBeCompletedIsAbandonedForAnother() {
        for (long seed = 1; seed <= 6; seed++) {
            Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, seed);
            Player a = game.getPlayers().get(0);
            for (int i = 0; i < 5; i++) {
                TestBoard.inPlay(game, a, "Mountain");
            }
            TestBoard.inHand(game, a, "Fiery Intervention");
            TestBoard.inHand(game, a, "Shock");
            RandomPlayerController randomPlayer = randomPlayerOf(game);
            randomPlayer.attach(game, null, null);

            List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
            assertNotNull(chosen, "both are playable");
            assertTrue(randomPlayer.playChosenSpellAbility(chosen.get(0)), "seed " + seed);
            assertEquals(1, game.getStack().size());
            assertEquals("Shock", game.getStack().peekAbility().getHostCard().getName(),
                    "seed " + seed + " first drew " + chosen.get(0).getHostCard());
        }
    }

    /**
     * A charm none of whose modes can be chosen is no candidate at all, so
     * the player passes rather than drawing a play it would have to abandon.
     */
    @Test
    void aCharmWithNoChoosableModeIsNotACandidate() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, 1L);
        Player a = game.getPlayers().get(0);
        for (int i = 0; i < 5; i++) {
            TestBoard.inPlay(game, a, "Mountain");
        }
        TestBoard.inHand(game, a, "Fiery Intervention");
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        randomPlayer.attach(game, null, null);

        assertNull(randomPlayer.chooseSpellAbilityToPlay(), "no creature, no artifact: nothing to draw, pass");
    }

    /**
     * The player draws by the verdict its decision records carry (FR-033,
     * FR-040): an instant a static forbids is no candidate, though Forge's
     * own {@code canPlay} and timing allow it.
     */
    @Test
    void aSpellAStaticForbidsIsNotACandidate() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN1, 1.0, 1L);
        Player a = game.getPlayers().get(0);
        Player b = game.getPlayers().get(1);
        game.getPhaseHandler().devModeSet(PhaseType.MAIN1, b);
        TestBoard.inPlay(game, b, "Grand Abolisher");
        TestBoard.inPlay(game, a, "Mountain");
        SpellAbility bolt = TestBoard.inHand(game, a, "Lightning Bolt").getFirstSpellAbility();
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        randomPlayer.attach(game, null, null);

        bolt.setActivatingPlayer(a);
        assertTrue(bolt.canPlay() && bolt.canCastTiming(a), "the board under test");
        assertNull(randomPlayer.chooseSpellAbilityToPlay(),
                "Grand Abolisher forbids it on its controller's turn: nothing to draw, pass");
    }

    /**
     * Land plays are candidates (FR-033a) but never the player's draw: they
     * stay the AI's. Crucible of Worlds lets A play the Forest in its
     * graveyard; the AI's land-drop check reads the card's plain land play,
     * which Crucible does not reach, so the player draws, and the permitted
     * land play is the one playable candidate it leaves out.
     */
    @Test
    void theRandomPlayerNeverDrawsALandPlay() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN1, 1.0, 1L);
        Player a = game.getPlayers().get(0);
        TestBoard.inPlay(game, a, "Crucible of Worlds");
        Card forest = TestBoard.inGraveyard(game, a, "Forest");
        game.getAction().checkStaticAbilities();
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        randomPlayer.attach(game, null, null);

        assertTrue(com.pricepredictor.connector.effects.PriorityCandidates.candidatesOf(game, a)
                        .stream().anyMatch(c -> c.ability().isLandAbility()
                                && c.ability().getHostCard() == forest && c.playable()),
                "the board under test: a playable land play from the graveyard");
        for (int i = 0; i < 10; i++) {
            List<SpellAbility> chosen = randomPlayer.chooseSpellAbilityToPlay();
            assertTrue(chosen == null || chosen.stream().noneMatch(SpellAbility::isLandAbility),
                    "the player drew a land play: " + chosen);
        }
    }

    /**
     * Scenario 15: a randomly drawn charm's modes are drawn, not the AI's —
     * Fiery Confluence chooses three with repeats, and across seeds the
     * chosen lists differ, repeats included.
     */
    @Test
    void aRandomlyDrawnCharmCastsWithDrawnModes() {
        java.util.Set<List<Integer>> mixes = new java.util.HashSet<>();
        boolean repeated = false;
        for (long seed = 1; seed <= 30; seed++) {
            Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, seed);
            Player a = game.getPlayers().get(0);
            for (int i = 0; i < 4; i++) {
                TestBoard.inPlay(game, a, "Mountain");
            }
            TestBoard.inHand(game, a, "Fiery Confluence");
            RandomPlayerController randomPlayer = randomPlayerOf(game);
            randomPlayer.attach(game, null, null);

            SpellAbility charm = randomPlayer.chooseSpellAbilityToPlay().get(0);
            assertTrue(randomPlayer.playChosenSpellAbility(charm), "seed " + seed);
            SpellAbility onStack = game.getStack().peekAbility();
            List<forge.game.spellability.AbilitySub> choices =
                    onStack.getAdditionalAbilityList("Choices");
            List<Integer> mix = new ArrayList<>();
            for (var mode : onStack.getChosenList()) {
                mix.add(choices.indexOf(mode));
            }
            assertEquals(3, mix.size(), "CharmNum 3: " + mix);
            repeated |= new java.util.HashSet<>(mix).size() < mix.size();
            mixes.add(mix);
        }
        assertTrue(mixes.size() > 3, "the modes are drawn: " + mixes);
        assertTrue(repeated, "a charm that may repeat modes sometimes does");
    }

    /** Scenario 4 by construction: mulligans, mana and land choice are never overridden. */
    @Test
    void landManaAndMulliganDecisionsAreNotOverridden() throws NoSuchMethodException {
        for (String method : List.of(
                "mulliganKeepHand", "payManaCost", "chooseManaFromPool", "tuckCardsViaMulligan")) {
            boolean overridden = false;
            for (var declared : RandomPlayerController.class.getDeclaredMethods()) {
                overridden |= declared.getName().equals(method);
            }
            assertFalse(overridden, method + " must stay the AI's (FR-023)");
        }
    }

    /**
     * A fork of the game does not act at random. {@code GameCopier}
     * clones the lobby player, so the fork's player gets a controller of this
     * class too; never attached, it is the ordinary AI.
     */
    @Test
    void aForkOfTheGameDoesNotActAtRandom() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN2, 1.0, 1L);
        Player a = game.getPlayers().get(0);
        pacifismWithOnlyAnOwnTarget(game, a);
        randomPlayerOf(game).attach(game, null, null);

        Game fork = new GameCopier(game).makeCopy();
        RandomPlayerController forked = GamePlayer.randomPlayerOf(fork).orElseThrow(
                () -> new AssertionError("the fork keeps the lobby-player subclass"));
        assertFalse(forked.isLive());

        List<SpellAbility> chosen = forked.chooseSpellAbilityToPlay();
        assertFalse(plays(chosen, "Pacifism"), "a fork's player defers to the AI: " + chosen);
    }

    /** Counts the resolutions of abilities of one card, off the game's bus. */
    public static final class ResolutionsOf {
        private final Card host;
        private final java.util.Map<Integer, Integer> byTurn = new java.util.TreeMap<>();
        private final Game game;

        ResolutionsOf(Game game, Card host) {
            this.game = game;
            this.host = host;
        }

        @com.google.common.eventbus.Subscribe
        public void onResolved(forge.game.event.GameEventSpellResolved event) {
            if (isAbilityOfHost(event)) {
                byTurn.merge(game.getPhaseHandler().getTurn(), 1, Integer::sum);
            }
        }

        private boolean isAbilityOfHost(forge.game.event.GameEventSpellResolved event) {
            if (event.spell() == null) {
                return false;
            }
            if (event.spell().getHostCard() == null) {
                return false;
            }
            return event.spell().getHostCard().getId() == host.getId();
        }
    }

    /**
     * FR-040 (research C9): a free activation whose resolution changed
     * nothing is not drawn again until the turn ends. The player's bears carry
     * "{0}: this creature has base power and toughness 2/2", which on a 2/2
     * changes nothing; the player, which never passes while something is
     * playable, would otherwise activate it at every priority. Played on the
     * real loop over three turns, both players' priorities included: once a
     * turn, and again the next turn.
     */
    @Test
    void aFreeActivationThatChangedNothingIsNotDrawnAgainThisTurn() {
        Game game = gameWithRandomPlayerA(PhaseType.MAIN1, 1.0, 7L);
        game.setAge(forge.game.GameStage.Play);
        Player a = game.getPlayers().get(0);
        Player b = game.getPlayers().get(1);
        for (Player player : List.of(a, b)) {
            for (int i = 0; i < 5; i++) {
                game.getAction().moveToLibrary(TestBoard.card(game, player, "Plains"), null, null);
            }
        }
        Card bears = TestBoard.inPlay(game, a, "Grizzly Bears");
        bears.addSpellAbility(forge.game.ability.AbilityFactory.getAbility(
                "AB$ Animate | Cost$ 0 | Power$ 2 | Toughness$ 2 | Defined$ Self"
                        + " | Duration$ Permanent | SpellDescription$ Base 2/2.", bears));
        ResolutionsOf resolutions = new ResolutionsOf(game, bears);
        game.subscribeToEvents(resolutions);
        RecordShardWriter writer = new RecordShardWriter(tempDir, new ShardId("run", 0, "l1"));
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        try (GameRecording recording = new GameRecording(
                GameRecordingRequest.of(game, writer, "run.0-l1.0", TestCaps.caps().interventions(0).probes(0).build())
                        .seeded(1L)
                        .withRandomPlayer(Refs.of(a)))) {
            recording.open();
            randomPlayer.attach(game, recording.priorityCandidates(), recording.fruitlessActivations());
            for (int step = 0; step < 400 && game.getPhaseHandler().getTurn() <= 3
                    && !game.isGameOver(); step++) {
                game.getPhaseHandler().mainLoopStep();
            }
        } finally {
            writer.close();
        }

        assertTrue(game.getPhaseHandler().getTurn() > 3, "the loop reached turn 4: turn "
                + game.getPhaseHandler().getTurn() + " " + game.getPhaseHandler().getPhase()
                + ", resolutions " + resolutions.byTurn + ", over " + game.isGameOver());
        assertEquals(java.util.Map.of(1, 1, 2, 1, 3, 1), resolutions.byTurn,
                "one activation per turn");
    }

    // ── attacks and blocks ──────────────────────────────────────────────

    /**
     * Scenario 2: with nothing restricting attacks, each creature attacks in
     * close to half the draws. The player writes no {@code attackers} record of
     * its own: the engine reports legality from the turn-based declaration,
     * before any controller declares, and that report covers this player as it
     * covers every other.
     */
    @Test
    void eachCreatureAttacksInAboutHalfTheDrawsAndTheRandomPlayerWritesNoLegalityRecord() {
        Game game = gameWithRandomPlayerA(PhaseType.COMBAT_DECLARE_ATTACKERS, 1.0, 7L);
        Player a = game.getPlayers().get(0);
        Player b = game.getPlayers().get(1);
        List<Card> creatures = List.of(
                TestBoard.inPlay(game, a, "Grizzly Bears"),
                TestBoard.inPlay(game, a, "Runeclaw Bear"),
                TestBoard.inPlay(game, a, "Hill Giant"),
                TestBoard.inPlay(game, a, "Grizzly Bears"));
        RecordShardWriter writer = new RecordShardWriter(tempDir, new ShardId("run", 0, "l1"));
        Path path = writer.path();
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        int draws = 400;
        int[] attacks = new int[creatures.size()];
        try (GameRecording recording = new GameRecording(
                GameRecordingRequest.of(game, writer, "run.0-l1.0", TestCaps.unprobed())
                        .seeded(1L)
                        .withRandomPlayer(Refs.of(a)))) {
            // Every collector live, so "no record" is the player's doing and not
            // a recording that never listened.
            recording.open();
            randomPlayer.attach(game, recording.priorityCandidates(), recording.fruitlessActivations());
            for (int draw = 0; draw < draws; draw++) {
                Combat combat = new Combat(a);
                game.getPhaseHandler().setCombat(combat);
                randomPlayer.declareAttackers(a, combat);
                for (int i = 0; i < creatures.size(); i++) {
                    if (combat.isAttacking(creatures.get(i))) {
                        attacks[i]++;
                        assertEquals(b, combat.getDefenderByAttacker(creatures.get(i)));
                    }
                }
            }
        } finally {
            writer.close();
        }

        for (int i = 0; i < creatures.size(); i++) {
            double share = attacks[i] / (double) draws;
            assertTrue(share > 0.4 && share < 0.6,
                    creatures.get(i) + " attacked in " + share + " of the draws");
        }
        // Nothing at all: the player's declarations write no record of any kind.
        assertFalse(Files.exists(path),
                "the engine's declaration hook records attacks, not the player");
    }

    /**
     * Scenario 17: the random player draws both a block and no block, and the
     * blocks it declares are its own creatures'. As with attacks, the player
     * writes no {@code blockers} record of its own.
     */
    @Test
    void aBlockDeclarationDrawsBothWaysAndTheRandomPlayerWritesNoLegalityRecord() {
        Game game = gameWithRandomPlayerA(PhaseType.COMBAT_DECLARE_BLOCKERS, 1.0, 3L);
        Player a = game.getPlayers().get(0);
        Player b = game.getPlayers().get(1);
        // B's turn: B attacks A with one creature, A has two it could block with.
        game.getPhaseHandler().devModeSet(PhaseType.COMBAT_DECLARE_BLOCKERS, b);
        Card attacker = TestBoard.inPlay(game, b, "Hill Giant");
        List<Card> blockers = List.of(
                TestBoard.inPlay(game, a, "Grizzly Bears"),
                TestBoard.inPlay(game, a, "Runeclaw Bear"));
        RecordShardWriter writer = new RecordShardWriter(tempDir, new ShardId("run", 0, "l1"));
        Path path = writer.path();
        RandomPlayerController randomPlayer = randomPlayerOf(game);
        boolean blockedOnce = false;
        boolean heldBackOnce = false;
        try (GameRecording recording = new GameRecording(
                GameRecordingRequest.of(game, writer, "run.0-l1.0", TestCaps.unprobed())
                        .seeded(1L)
                        .withRandomPlayer(Refs.of(a)))) {
            // Every collector live, so "no record" is the player's doing and not
            // a recording that never listened.
            recording.open();
            randomPlayer.attach(game, recording.priorityCandidates(), recording.fruitlessActivations());
            for (int draw = 0; draw < 100; draw++) {
                Combat combat = new Combat(b);
                combat.addAttacker(attacker, a);
                game.getPhaseHandler().setCombat(combat);
                randomPlayer.declareBlockers(a, combat);
                List<Card> declared = new ArrayList<>(combat.getBlockers(attacker));
                blockedOnce |= !declared.isEmpty();
                heldBackOnce |= declared.isEmpty();
                for (Card blocker : declared) {
                    assertTrue(blockers.contains(blocker), "only the player's creatures block");
                }
            }
        } finally {
            writer.close();
        }

        assertTrue(blockedOnce && heldBackOnce, "no block and a block are both drawn");
        assertFalse(Files.exists(path),
                "the engine's declaration hook records blocks, not the player");
    }

    // ── the match-level draw ────────────────────────────────────────────

    /** Scenario 1: one match in eight has a random player, A or B alike. */
    @Test
    void closeToOneMatchInEightHasARandomPlayerOnEitherSide() {
        CollectionCaps caps = TestCaps.caps().randomPlayer(new TestCaps.RandomPlayer(0.125, 0.5)).build();
        Random random = new Random(11L);
        int draws = 40_000;
        int a = 0;
        int b = 0;
        for (int i = 0; i < draws; i++) {
            Optional<Side> randomPlayer = GamePlayer.drawRandomPlayer(caps, random);
            if (randomPlayer.equals(Optional.of(Side.A))) {
                a++;
            } else if (randomPlayer.equals(Optional.of(Side.B))) {
                b++;
            }
        }
        double share = (a + b) / (double) draws;
        assertTrue(share > 0.11 && share < 0.14, "share " + share);
        assertTrue(a > 0.4 * (a + b) && a < 0.6 * (a + b), "side A " + a + " of " + (a + b));
    }

    @Test
    void aShareOfZeroMakesNobodyARandomPlayer() {
        Random random = new Random(1L);
        for (int i = 0; i < 1000; i++) {
            assertEquals(Optional.empty(),
                    GamePlayer.drawRandomPlayer(CollectionCaps.defaults(), random));
        }
    }
}
