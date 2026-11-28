package com.pricepredictor.connector.effects;

import forge.game.CardTraitBase;
import forge.game.card.CardState;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.Trigger;

import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * The one trait a keyword built that grants an SVar, among the traits it built.
 *
 * <p>A keyword that builds several traits (a saga's chapters, a dungeon's
 * rooms) names every SVar it grants in its own text, so each trait it built
 * names them all ({@link GrantingLineSearch}). Only the chain of the trait that
 * grants an SVar is that SVar's text.
 */
final class BuiltChainNaming {

    private BuiltChainNaming() {
    }

    /**
     * {@code line}, the key of the lines {@code naming}, narrowed to the one
     * trait they built that grants {@code svar} when it is a keyword's bare
     * key and there is one ({@link #keyOf}).
     */
    static ProvenanceKey narrow(ProvenanceKey line, List<CardTraitBase> naming, String svar) {
        if (line == null || line.built() != null) return line;
        ProvenanceKey built = keyOf(naming, svar);
        return built == null ? line : built;
    }

    /**
     * The {@code built} key of the one trait of {@code naming} whose own chain
     * is the SVar {@code svar}, or null when none or several are (Song of
     * Freyalise's chapters I and II both are the mana ability's), so that no
     * index is guessed.
     */
    static ProvenanceKey keyOf(List<CardTraitBase> naming, String svar) {
        Set<ProvenanceKey> named = new HashSet<>();
        for (CardTraitBase line : naming) {
            if (chainIs(line, svar)) named.add(ProvenanceResolver.keyFor(line, 0));
        }
        return named.size() == 1 ? named.iterator().next() : null;
    }

    /**
     * Whether the effect {@code trait} executes, or a sub-ability below it,
     * parses from the text of {@code svar}. A keyword's trait carries no
     * {@code Execute$} naming it (a chapter's), so the chain is matched by its
     * parameters.
     */
    private static boolean chainIs(CardTraitBase trait, String svar) {
        CardState state = trait.getCardState();
        SpellAbility effect = trait instanceof Trigger trigger ? trigger.ensureAbility()
                : trait instanceof SpellAbility ability ? ability : null;
        if (state == null) return false;
        for (SpellAbility link = effect; link != null; link = link.getSubAbility()) {
            Map<String, String> params = link.getOriginalMapParams();
            if (params != null && GrantingLineSearch.parsesTo(state.getSVar(svar), params)) return true;
        }
        return false;
    }
}
