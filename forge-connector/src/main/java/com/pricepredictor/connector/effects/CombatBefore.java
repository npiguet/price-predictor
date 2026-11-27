package com.pricepredictor.connector.effects;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;

/**
 * The combat a clause is read against: every attacker and blocker, and the
 * attackers not yet blocked, before the clause ran.
 *
 * <p>A creature that joins combat through a resolution (put onto the
 * battlefield attacking or blocking, conjured and made to attack, a sneak
 * cast, a creature made to block) is not declared, and the bus says only
 * that the combat changed. Read as the combatants after the clause less
 * those before it, so a rule needs no list of the parameters ({@code
 * TokenAttacking$}, {@code Attacking$}, {@code Blocking$}, ...) a script asks
 * for it with. A combatant is the card as an object on the battlefield, its
 * id and the timestamp its last zone change gave it ({@code
 * Card.equalsWithGameTimestamp}): a melded card keeps its front card's id,
 * so Mishra, Lost to Phyrexia entering attacking is read as joining combat
 * where Mishra, Claimed by Gix left it.
 *
 * <p>An attacker is blocked once Forge says so or once a creature blocks it:
 * {@code Block} and {@code Camouflage} add blockers without setting the
 * attacker's band blocked, which Forge does only when blockers are declared,
 * and an attacker stays blocked when its blockers leave (506.4).
 *
 * @param combatants every attacker and blocker; empty outside combat
 * @param unblocked  the attackers no creature blocked and Forge holds unblocked
 */
record CombatBefore(Set<Combatant> combatants, List<Card> unblocked) {

    /** A card in combat, as the object its last zone change made. */
    record Combatant(int id, long timestamp) {

        static Combatant of(Card card) {
            return new Combatant(card.getId(), card.getGameTimestamp());
        }
    }

    /** The combat of {@code game} now. */
    static CombatBefore of(Game game) {
        Set<Combatant> ids = new HashSet<>();
        List<Card> unblocked = new ArrayList<>();
        Combat combat = game.getCombat();
        if (combat != null) {
            combat.getAttackers().forEach(card -> ids.add(Combatant.of(card)));
            combat.getAllBlockers().forEach(card -> ids.add(Combatant.of(card)));
            combat.getAttackers().stream().filter(attacker -> !blocked(combat, attacker)).forEach(unblocked::add);
        }
        return new CombatBefore(ids, unblocked);
    }

    /**
     * Every change to combat the clause made: {@code entered_attacking} on
     * the attackers who joined, {@code entered_blocking} on the blockers who
     * joined, {@code became_blocked} on the attackers it blocked; each only
     * when it names someone.
     */
    List<EffectEvent> changes(Game game) {
        List<EffectEvent> events = new ArrayList<>(entries(game));
        becameBlocked(game).ifPresent(events::add);
        return events;
    }

    /** {@code entered_attacking} and {@code entered_blocking}, each only when someone joined. */
    List<EffectEvent> entries(Game game) {
        Combat combat = game.getCombat();
        List<EffectEvent> events = new ArrayList<>();
        if (combat != null) {
            joined(combat.getAttackers(), StateFlag.ENTERED_ATTACKING).ifPresent(events::add);
            joined(combat.getAllBlockers(), StateFlag.ENTERED_BLOCKING).ifPresent(events::add);
        }
        return events;
    }

    /**
     * {@code became_blocked} on every attacker the clause blocked, with the
     * blockers now blocking them ({@code BecomesBlocked} leaves none, a
     * {@code Block} clause names its blocker); empty when none became blocked.
     */
    Optional<EffectEvent> becameBlocked(Game game) {
        Combat combat = game.getCombat();
        if (combat == null) {
            return Optional.empty();
        }
        EffectEvent event = new EffectEvent(EventType.BECAME_BLOCKED);
        List<String> blockers = new ArrayList<>();
        for (Card attacker : unblocked) {
            if (combat.isAttacking(attacker) && blocked(combat, attacker)) {
                event.subject(Refs.of(attacker));
                addBlockers(combat.getBlockers(attacker), blockers);
            }
        }
        return event.subjects().isEmpty()
                ? Optional.empty() : Optional.of(event.param(EventParam.BLOCKERS, blockers));
    }

    private Optional<EffectEvent> joined(Iterable<Card> now, StateFlag flag) {
        EffectEvent event = new EffectEvent(EventType.STATE_FLAG_CHANGE)
                .flag(flag, true);
        for (Card card : now) {
            if (!combatants.contains(Combatant.of(card))) {
                event.subject(Refs.of(card));
            }
        }
        return event.subjects().isEmpty() ? Optional.empty() : Optional.of(event);
    }

    private static boolean blocked(Combat combat, Card attacker) {
        return combat.isBlocked(attacker) || !combat.getBlockers(attacker).isEmpty();
    }

    /** Each of {@code blocking}'s refs not already in {@code blockers}, onto it, in order. */
    private static void addBlockers(Iterable<Card> blocking, List<String> blockers) {
        for (Card blocker : blocking) {
            String ref = Refs.of(blocker);
            if (!blockers.contains(ref)) {
                blockers.add(ref);
            }
        }
    }
}
