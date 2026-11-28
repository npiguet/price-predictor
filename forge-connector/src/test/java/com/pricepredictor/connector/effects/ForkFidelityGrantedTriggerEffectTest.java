package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.ai.simulation.GameCopier;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.Trigger;
import forge.game.trigger.TriggerType;
import forge.game.trigger.WrappedAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The effect card a trigger a card granted itself made (a Class level's, a
 * static's {@code AddTrigger$}) names the line that granted the trigger, in
 * the copy as live.
 */
@ExtendWith(ForgeExtension.class)
class ForkFidelityGrantedTriggerEffectTest {

    /** Gossip's Talent at level 2: its attack trigger makes an effect card that names the Class line. */
    @Disabled("needs the n04b branch's Forge, installed after the round")
    @Test
    void aCopyKeepsTheLineOfAnEffectMadeByAClassLevelsTrigger() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.COMBAT_DECLARE_ATTACKERS);
        Player you = live.getPlayers().get(0);
        Card talent = TestBoard.inPlay(live, you, "Gossip's Talent");
        talent.setClassLevel(2);
        Card bears = TestBoard.inPlay(live, you, "Grizzly Bears");
        Combat combat = new Combat(you);
        combat.addAttacker(bears, live.getPlayers().get(1));
        live.getPhaseHandler().setCombat(combat);
        live.getAction().checkStaticAbilities();

        resolve(you, talent, TriggerType.AttackersDeclared, bears);

        assertEquals(List.of(), differencesAfterACopy(live));
    }

    /** Outpost Siege choosing Khans: its upkeep trigger's effect card names the static that granted the trigger. */
    @Disabled("needs the n04b branch's Forge, installed after the round")
    @Test
    void aCopyKeepsTheLineOfAnEffectMadeByAStaticsGrantedTrigger() {
        Game live = TestBoard.startedTwoPlayerGame(PhaseType.UPKEEP);
        Player you = live.getPlayers().get(0);
        Card siege = TestBoard.inPlay(live, you, "Outpost Siege");
        siege.setChosenMode("Khans");
        live.getAction().checkStaticAbilities();
        live.getAction().moveToLibrary(TestBoard.card(live, you, "Mountain"), null, null);

        resolve(you, siege, TriggerType.Phase, null);

        assertEquals(List.of(), differencesAfterACopy(live));
    }

    /** The first trigger of {@code host} of {@code mode}, put on the stack as the trigger handler does, and resolved. */
    private static void resolve(Player controller, Card host, TriggerType mode, Card target) {
        Trigger trigger = host.getTriggers().stream().filter(t -> t.getMode() == mode).findFirst().orElseThrow();
        SpellAbility execute = trigger.ensureAbility();
        execute.setActivatingPlayer(controller);
        if (target != null) {
            execute.resetTargets();
            execute.getTargets().add(target);
        }
        WrappedAbility wrapped = new WrappedAbility(trigger, execute, controller);
        wrapped.setActivatingPlayer(controller);
        TestBoard.castAndResolve(controller.getGame(), wrapped);
    }

    /** What a copy of {@code live} differs from it in, with the keys the command zone's effect names. */
    private static List<String> differencesAfterACopy(Game live) {
        Game fork = new GameCopier(live).makeCopy();
        Card effect = live.getCardsIn(ZoneType.Command).get(0);
        String why = "live " + ProvenanceResolver.resolve(effect.getEffectSourceAbility()) + "; fork "
                + ProvenanceResolver.resolve(fork.getCardState(effect).getEffectSourceAbility());
        List<String> differences = ForkFidelity.differences(live, fork);
        return differences.isEmpty() ? differences : Stream.concat(Stream.of(why), differences.stream()).toList();
    }
}
