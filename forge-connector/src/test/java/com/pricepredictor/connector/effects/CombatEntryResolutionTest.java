package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.game.Game;
import forge.game.GameStage;
import forge.game.ability.AbilityKey;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.AlternativeCost;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.TriggerType;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static com.pricepredictor.connector.effects.RecordEvents.events;
import static com.pricepredictor.connector.effects.RecordPicks.only;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A creature that joins combat through a resolution, and an attacker a
 * resolution blocks, read off the real card's resolution: each API that puts
 * a creature onto the battlefield attacking or blocking, adds one to combat
 * or makes one block writes {@code entered_attacking} or {@code
 * entered_blocking} on the creature, and {@code became_blocked} on an
 * attacker it blocked, in the resolution's effect half.
 */
@ExtendWith(ForgeExtension.class)
class CombatEntryResolutionTest {

    private static final String WHY = "for the resolution hook";

    @TempDir
    Path tempDir;

    /**
     * A started game in one combat step of the first player's turn, both players
     * answering yes to every "you may".
     */
    private record Fight(Game game, Player you, Player opponent) {

        static Fight at(PhaseType step) {
            Game game = TestBoard.twoPlayerGame(step,
                    DecliningPlayer.accepting("a"), DecliningPlayer.accepting("b"));
            game.setAge(GameStage.Play);
            return new Fight(game, game.getPlayers().get(0), game.getPlayers().get(1));
        }

        Card yours(String name) {
            return TestBoard.inPlay(game, you, name);
        }

        Card theirs(String name) {
            return TestBoard.inPlay(game, opponent, name);
        }

        /** Each of {@code attackers} attacking the opponent, set on the game, blocked as the step leaves it. */
        Combat attacking(Card... attackers) {
            Combat combat = new Combat(you);
            for (Card attacker : attackers) {
                combat.addAttacker(attacker, opponent);
                if (game.getPhaseHandler().getPhase() == PhaseType.COMBAT_DECLARE_BLOCKERS) {
                    combat.setBlocked(attacker, false);
                }
            }
            game.getPhaseHandler().setCombat(combat);
            return combat;
        }

        /** {@code attacker}'s attack triggers, as the declaration runs them. */
        void attacks(Card attacker) {
            CombatUtil.checkDeclaredAttacker(game, attacker, game.getCombat(), true);
        }

        /** {@code name} from {@code caster}'s hand on the stack, cast at {@code target}. */
        void cast(Player caster, String name, Card target) {
            SpellAbility spell = TestBoard.spellOf(TestBoard.inHand(game, caster, name), caster);
            spell.resetTargets();
            spell.getTargets().add(target);
            game.getStack().addAndUnfreeze(spell);
        }
    }

    /**
     * The records of {@code setUp} played, the top of the stack then resolved
     * (the triggers it set off and those waiting put on it first), and the
     * next step entered.
     */
    private List<String> resolving(Fight fight, ShardRun.Played setUp) throws Throwable {
        Game game = fight.game();
        return ShardRun.recordsWithClauseHook(tempDir, game, WHY, () -> {
            game.getTriggerHandler().resetActiveTriggers();
            setUp.run();
            game.getTriggerHandler().runWaitingTriggers();
            game.getStack().addAllTriggeredAbilitiesToStack();
            game.getStack().resolveStack();
            game.getAction().checkStateEffects(false);
            TestBoard.nextStep(game);
        });
    }

    /** An event's {@code params}. */
    private static Map<String, Object> params(Map<String, Object> event) {
        return RecordLines.asMap(event.get("params"));
    }

    /** The record's {@code state_flag_change} events flagging {@code flag}. */
    private static List<Map<String, Object>> flagged(String record, String flag) {
        return events(record).stream()
                .filter(event -> "state_flag_change".equals(event.get("type")) && flag.equals(params(event).get("flag")))
                .toList();
    }

    /** One {@code flag} event in {@code half}, naming {@code creature} alone. */
    private static void flaggedOnce(String half, String flag, Card creature) {
        List<Map<String, Object>> found = flagged(half, flag);
        assertEquals(1, found.size(), half);
        assertEquals(List.of(Refs.of(creature)), found.get(0).get("subjects"), half);
    }

    /** One {@code became_blocked} in {@code half}: {@code attacker}, by {@code blocker}. */
    private static void blockedOnce(String half, Card attacker, Card blocker) {
        List<Map<String, Object>> found = events(half).stream()
                .filter(event -> "became_blocked".equals(event.get("type"))).toList();
        assertEquals(1, found.size(), half);
        assertEquals(List.of(Refs.of(attacker)), found.get(0).get("subjects"), half);
        assertEquals(List.of(Refs.of(blocker)), params(found.get(0)).get("blockers"), half);
    }

    /** The one attacker in {@code combat} that is none of {@code declared}. */
    private static Card joined(Combat combat, Card... declared) {
        List<Card> joined = combat.getAttackers().stream()
                .filter(attacker -> !List.of(declared).contains(attacker)).toList();
        assertEquals(1, joined.size(), "the premise: one creature joined the attack");
        return joined.get(0);
    }

    // ── entering combat attacking ───────────────────────────────────────

    /**
     * Jet, Rebel Leader attacking, Grizzly Bears on top of your library: its
     * {@code Dig} puts the bears onto the battlefield tapped and attacking.
     */
    @Test
    void aDigPutsACreatureInAttacking() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_ATTACKERS);
        fight.game().getAction().moveToLibrary(TestBoard.card(fight.game(), fight.you(), "Grizzly Bears"), null);
        Card jet = fight.yours("Jet, Rebel Leader");
        Combat combat = fight.attacking(jet);

        List<String> records = resolving(fight, () -> fight.attacks(jet));

        flaggedOnce(only(records, "resolution", "cardsfolder/j/jet_rebel_leader.txt"),
                "entered_attacking", joined(combat, jet));
    }

    /**
     * Raph & Mikey, Troublemakers attacking, Grizzly Bears in your library:
     * its {@code DigUntil} reveals to the bears and puts them in attacking.
     */
    @Test
    void aDigUntilPutsACreatureInAttacking() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_ATTACKERS);
        fight.game().getAction().moveToLibrary(TestBoard.card(fight.game(), fight.you(), "Grizzly Bears"), null);
        Card turtles = fight.yours("Raph & Mikey, Troublemakers");
        Combat combat = fight.attacking(turtles);

        List<String> records = resolving(fight, () -> fight.attacks(turtles));

        flaggedOnce(only(records, "resolution", "cardsfolder/r/raph_mikey_troublemakers.txt"),
                "entered_attacking", joined(combat, turtles));
    }

    /**
     * Mishra, Claimed by Gix and Phyrexian Dragon Engine attacking: the
     * attack trigger's {@code Meld} melds them into Mishra, Lost to
     * Phyrexia, which enters tapped and attacking.
     */
    @Test
    void aMeldPutsTheMeldedCreatureInAttacking() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_ATTACKERS);
        Card mishra = fight.yours("Mishra, Claimed by Gix");
        Card engine = fight.yours("Phyrexian Dragon Engine");
        Combat combat = fight.attacking(mishra, engine);

        List<String> records = resolving(fight, () -> {
            Map<AbilityKey, Object> params = AbilityKey.newMap();
            params.put(AbilityKey.Attackers, combat.getAttackers());
            params.put(AbilityKey.AttackingPlayer, fight.you());
            params.put(AbilityKey.AttackedTarget, List.of(fight.opponent()));
            fight.game().getTriggerHandler().runTrigger(TriggerType.AttackersDeclared, params, false);
        });

        String half = only(records, "resolution", "cardsfolder/m/mishra_claimed_by_gix_mishra_lost_to_phyrexia.txt");
        flaggedOnce(half, "entered_attacking", joined(combat));
    }

    /**
     * Kari Zev, Crew of Two attacking: its trigger conjures Ragavan onto the
     * battlefield tapped, then its {@code ChangeCombatants} makes Ragavan
     * attack.
     */
    @Test
    void aChangeCombatantsAddsAnAttacker() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_ATTACKERS);
        Card kari = fight.yours("Kari Zev, Crew of Two");
        Combat combat = fight.attacking(kari);

        List<String> records = resolving(fight, () -> fight.attacks(kari));

        flaggedOnce(only(records, "resolution", "cardsfolder/k/kari_zev_crew_of_two.txt"),
                "entered_attacking", joined(combat, kari));
    }

    /**
     * Your Grizzly Bears attacking unblocked: Foot Ninjas cast for its sneak
     * cost, the bears returned to your hand, enters tapped and attacking.
     */
    @Test
    void aSneakCastEntersAttacking() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_BLOCKERS);
        Card bears = fight.yours("Grizzly Bears");
        Combat combat = fight.attacking(bears);
        Card ninjas = TestBoard.inHand(fight.game(), fight.you(), "Foot Ninjas");
        SpellAbility sneak = ninjas.getSpellAbilities().stream()
                .filter(sa -> sa.getAlternativeCost() == AlternativeCost.Sneak).findFirst().orElseThrow();
        sneak.setActivatingPlayer(fight.you());

        List<String> records = resolving(fight, () -> {
            Card returned = fight.game().getAction().moveToHand(bears, null);
            sneak.addCostToHashList(returned, "Returned", true);
            fight.game().getStack().addAndUnfreeze(sneak);
        });

        Card entered = fight.game().getCardState(ninjas);
        assertTrue(entered.isInZone(ZoneType.Battlefield) && combat.isAttacking(entered),
                "the premise: the ninjas entered attacking");
        flaggedOnce(only(records, "resolution", "cardsfolder/f/foot_ninjas.txt"), "entered_attacking", entered);
    }

    // ── entering combat blocking, and the attacker it blocks ────────────

    /**
     * The opponent's Noble Ox entering while your Grizzly Bears attack it
     * unblocked, its enters trigger run as the move runs it: the trigger's
     * {@code Block} makes the ox block the bears, which become blocked by it.
     */
    @Test
    void aBlockMakesANewBlockerAndABlockedAttacker() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_BLOCKERS);
        Card bears = fight.yours("Grizzly Bears");
        Combat combat = fight.attacking(bears);
        Card[] ox = new Card[1];

        List<String> records = resolving(fight, () -> {
            ox[0] = fight.theirs("Noble Ox");
            fight.game().getTriggerHandler().resetActiveTriggers();
            Map<AbilityKey, Object> params = AbilityKey.mapFromCard(ox[0]);
            params.put(AbilityKey.Origin, ZoneType.Hand.name());
            params.put(AbilityKey.Destination, ZoneType.Battlefield.name());
            fight.game().getTriggerHandler().runTrigger(TriggerType.ChangesZone, params, false);
        });

        assertTrue(combat.isBlocking(ox[0], bears), "the premise: the ox blocks the bears");
        String half = only(records, "resolution", "cardsfolder/n/noble_ox.txt");
        flaggedOnce(half, "entered_blocking", ox[0]);
        blockedOnce(half, bears, ox[0]);
    }

    /**
     * Flash Foliage cast by the opponent at your attacking Grizzly Bears: its
     * {@code Token} makes a Saproling blocking the bears, which become
     * blocked by it.
     */
    @Test
    void aTokenMadeBlockingBlocksItsAttacker() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_BLOCKERS);
        Card bears = fight.yours("Grizzly Bears");
        Combat combat = fight.attacking(bears);

        List<String> records = resolving(fight, () -> fight.cast(fight.opponent(), "Flash Foliage", bears));

        Card saproling = combat.getBlockers(bears).get(0);
        String half = only(records, "resolution", "cardsfolder/f/flash_foliage.txt");
        flaggedOnce(half, "entered_blocking", saproling);
        blockedOnce(half, bears, saproling);
    }

    /**
     * Mirror Match cast by the opponent while your Grizzly Bears attack:
     * its {@code CopyPermanent} makes a copy of the bears blocking them,
     * which become blocked by it.
     */
    @Test
    void aCopyMadeBlockingBlocksItsAttacker() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_BLOCKERS);
        Card bears = fight.yours("Grizzly Bears");
        Combat combat = fight.attacking(bears);

        List<String> records = resolving(fight, () -> {
            SpellAbility spell = TestBoard.spellOf(TestBoard.inHand(fight.game(), fight.opponent(), "Mirror Match"),
                    fight.opponent());
            fight.game().getStack().addAndUnfreeze(spell);
        });

        Card copy = combat.getBlockers(bears).get(0);
        String half = only(records, "resolution", "cardsfolder/m/mirror_match.txt");
        flaggedOnce(half, "entered_blocking", copy);
        blockedOnce(half, bears, copy);
    }

    /**
     * The opponent's Aetherplasm blocking your Grizzly Bears, Hill Giant in
     * the opponent's hand: its trigger returns Aetherplasm and puts the
     * giant onto the battlefield blocking the bears through {@code
     * ChangeZone}. The bears were blocked before, so they do not become
     * blocked again; the giant entered blocking.
     */
    @Test
    void aCreaturePutOntoTheBattlefieldBlockingEnteredBlocking() throws Throwable {
        Fight fight = Fight.at(PhaseType.COMBAT_DECLARE_BLOCKERS);
        Card bears = fight.yours("Grizzly Bears");
        Card plasm = fight.theirs("Aetherplasm");
        Combat combat = TestBoard.blockedCombat(
                new TestBoard.CombatSides(fight.game(), fight.you(), fight.opponent()), bears, plasm);
        Card giant = TestBoard.inHand(fight.game(), fight.opponent(), "Hill Giant");

        List<String> records = resolving(fight, () -> {
            Map<AbilityKey, Object> params = AbilityKey.newMap();
            params.put(AbilityKey.Attacker, bears);
            params.put(AbilityKey.Blockers, combat.getBlockers(bears));
            params.put(AbilityKey.Defender, fight.opponent());
            params.put(AbilityKey.DefendingPlayer, fight.opponent());
            fight.game().getTriggerHandler().runTrigger(TriggerType.AttackerBlocked, params, false);
        });

        Card entered = fight.game().getCardState(giant);
        assertTrue(combat.isBlocking(entered, bears), "the premise: the giant blocks the bears");
        String half = only(records, "resolution", "cardsfolder/a/aetherplasm.txt");
        flaggedOnce(half, "entered_blocking", entered);
        assertTrue(events(half).stream().noneMatch(event -> "became_blocked".equals(event.get("type"))), half);
    }
}
