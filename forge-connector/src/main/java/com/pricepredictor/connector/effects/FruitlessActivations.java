package com.pricepredictor.connector.effects;

import forge.game.Game;
import forge.game.spellability.SpellAbility;

import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * The free activations whose resolution changed nothing this turn, which the
 * random player does not draw again until the turn ends (FR-040, research C9).
 *
 * <p>The player never passes while something is playable, so a free repeatable
 * ability that does nothing — a Gigantoplasm setting its base to 0/0 under a
 * +2/+2 boost — would be activated until the game's own limits stop it, and
 * fill a corpus with one record. The collector is what sees that a
 * resolution did nothing, so it reports it here, and the player filters what
 * it reports from its candidates.
 *
 * <p>A free activation still on the stack counts too. The activating player
 * keeps priority, so the player would stack the same free activation again and
 * again before the first resolved and showed whether it changes anything; it
 * waits for that resolution instead.
 *
 * <p>Keyed by the card and the activated ability's printed line, as the
 * player's candidates name them; an ability no line made, one an Aura or an
 * Equipment grants, is keyed by the card and the ability's text. The turn's
 * set is cleared, and the activations no longer on the stack are dropped, at
 * the first report, query or pending activation of a new turn.
 */
public final class FruitlessActivations {

    /** The line's key, or, for an ability no line made, its text. */
    private record Activation(int cardId, ProvenanceKey key, String text) {

        static Activation of(SpellAbility ability, ProvenanceKey key) {
            return key == null
                    ? new Activation(ability.getHostCard().getId(), null, String.valueOf(ability.getDescription()))
                    : new Activation(ability.getHostCard().getId(), key.root(), "");
        }
    }

    private final Game game;
    private final Set<Activation> thisTurn = new HashSet<>();
    /** The free activations on the stack, by the id of the ability there. */
    private final Map<Integer, Activation> onStack = new HashMap<>();
    private int turn = Integer.MIN_VALUE;

    FruitlessActivations(Game game) {
        this.game = game;
    }

    /**
     * Whether a resolution's effect halves changed nothing: no event at all,
     * or only an {@code ability_change} that granted and removed nothing — an
     * {@code Animate} that sets power and toughness alone writes one such,
     * whether or not the stats moved, and a stat that moved is an event of
     * its own.
     */
    static boolean changesNothing(List<EffectEvent> events) {
        for (EffectEvent event : events) {
            if (!isEmptyAbilityChange(event)) {
                return false;
            }
        }
        return true;
    }

    /** An {@code ability_change} that granted nothing and removed nothing. */
    private static boolean isEmptyAbilityChange(EffectEvent event) {
        return event.type() == EventType.ABILITY_CHANGE
                && grantsNothing(event)
                && !Boolean.TRUE.equals(event.param(EventParam.REMOVED));
    }

    private static boolean grantsNothing(EffectEvent event) {
        Object abilities = event.param(EventParam.ABILITIES);
        return "".equals(String.valueOf(abilities == null ? "" : abilities));
    }

    /** A free activation of the line {@code key} has been put on the stack. */
    void pending(SpellAbility onStackAbility, ProvenanceKey key) {
        if (onStackAbility.getHostCard() == null) {
            return;
        }
        current();
        onStack.put(onStackAbility.getId(), Activation.of(onStackAbility, key));
    }

    /** The activation of {@code ability}, of the line {@code key} if it has one, changed nothing. */
    void report(SpellAbility ability, ProvenanceKey key) {
        if (ability == null || ability.getHostCard() == null) {
            return;
        }
        current();
        thisTurn.add(Activation.of(ability, key));
    }

    /** How many free activations are remembered as on the stack. */
    int trackedOnStack() {
        return onStack.size();
    }

    /**
     * Whether {@code ability}, a candidate of the player's priority stop, is an
     * activation that changed nothing earlier this turn, or a free one whose
     * earlier activation is still on the stack.
     */
    public boolean isFruitless(SpellAbility ability) {
        current();
        dropResolved();
        if (nothingRemembered() || hasNoHost(ability)) {
            return false;
        }
        Activation activation = Activation.of(ability, ProvenanceResolver.of(ability));
        return thisTurn.contains(activation) || onStack.containsValue(activation);
    }

    private boolean nothingRemembered() {
        return thisTurn.isEmpty() && onStack.isEmpty();
    }

    private static boolean hasNoHost(SpellAbility ability) {
        return ability == null || ability.getHostCard() == null;
    }

    /** Forget the pending activations that have left the stack, however they left. */
    private void dropResolved() {
        if (onStack.isEmpty()) {
            return;
        }
        Set<Integer> ids = new HashSet<>();
        game.getStack().forEach(instance -> {
            if (instance.getSpellAbility() != null) {
                ids.add(instance.getSpellAbility().getId());
            }
        });
        onStack.keySet().retainAll(ids);
    }

    private void current() {
        int now = game.getPhaseHandler().getTurn();
        if (now != turn) {
            thisTurn.clear();
            dropResolved();
            turn = now;
        }
    }
}
