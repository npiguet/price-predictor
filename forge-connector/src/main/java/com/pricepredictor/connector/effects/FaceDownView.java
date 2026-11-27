package com.pricepredictor.connector.effects;

import forge.card.CardStateName;
import forge.game.card.Card;
import forge.game.card.CardCopyService;

/**
 * A face-down card as the snapshot shows it: in its face-down state, whatever
 * state Forge holds at the moment of reading.
 *
 * <p>{@code Card.turnFaceUp} sets the face-up state first and clears the
 * face-down flag after, publishing the stats event the collector reads on in
 * between. A card read there is face down by its flag and shows its real face
 * as its own: its subtypes, and its printed lines in force. Read on a
 * last-known copy turned face down, it shows the face-down state with the real
 * face beside it, as every other face-down card does, and the game's card is
 * not touched.
 */
final class FaceDownView {

    private FaceDownView() {
    }

    /** Whether {@code card} is face down by its flag while its real face is the state up. */
    static boolean showsRealFace(Card card) {
        return card.isFaceDown() && card.getCurrentStateName() != CardStateName.FaceDown;
    }

    /** The card turned face down on a last-known copy, or {@code card} itself when it already shows that. */
    static Card of(Card card) {
        if (!showsRealFace(card)) {
            return card;
        }
        try {
            return new CardCopyService(card).getLKICopy();
        } catch (RuntimeException e) {
            return card;
        }
    }
}
