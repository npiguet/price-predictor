package com.pricepredictor.connector.effects;

import forge.game.card.Card;
import forge.game.card.CardState;
import forge.game.CardTraitBase;

import java.util.List;

/**
 * The trait a token copy of a token copy holds a copy of. Forge's copy of a
 * trait keeps the state the copied card kept: a second token's trigger that
 * the first token's copy effect added has the first token's state, yet is a
 * new object, in no list of that state, so an identity search finds nothing.
 * The second token's own list is built in the first one's order, so the
 * trait stands at the same position in both.
 */
final class CopiedTraits {

    private CopiedTraits() {
    }

    /**
     * The trait of {@code kept}, the state {@code trait} kept, that {@code trait}
     * copies: the one at its position in the state of the card holding it,
     * with the same script parameters. Null when {@code kept} is a card's
     * state that is no token copy's, when the holder is {@code kept}'s own
     * card, and when no such trait is there.
     */
    static CardTraitBase originalOf(CardState kept, CardTraitBase trait, TraitKind kind) {
        Card holder = trait.getHostCard();
        if (holder == null || holder == kept.getCard()) {
            return null;
        }
        return KeywordPrinters.isStateCopy(kept.getCard()) ? atSamePosition(kept, holder, trait, kind) : null;
    }

    private static CardTraitBase atSamePosition(CardState kept, Card holder, CardTraitBase trait, TraitKind kind) {
        List<? extends CardTraitBase> held = ForgeFields.traitsThrough(holder.getCurrentState(), kind, List.of());
        List<? extends CardTraitBase> own = ForgeFields.traitsThrough(kept, kind, List.of());
        if (held == null || own == null) {
            return null;
        }
        int index = PrintedSlice.indexIn(held, trait);
        return index >= 0 && index < own.size() && alike(trait, own.get(index)) ? own.get(index) : null;
    }

    private static boolean alike(CardTraitBase trait, CardTraitBase candidate) {
        return trait.getOriginalMapParams().equals(candidate.getOriginalMapParams());
    }
}
