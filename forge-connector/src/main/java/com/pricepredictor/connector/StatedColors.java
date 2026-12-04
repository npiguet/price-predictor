package com.pricepredictor.connector;

import forge.card.ColorSet;
import forge.card.ICardFace;
import forge.card.MagicColor;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * The colors a Forge face states with a {@code Colors:} line rather than
 * takes from its mana cost: a color indicator, a back face or a token with
 * no mana cost, a card such as Crimson Kobolds whose cost has no color pip.
 *
 * <p>Forge gives a face without a {@code Colors:} line the colors of its mana
 * cost, so a face whose colors differ from its cost's states them. A
 * {@code Colors:} line that repeats the cost's colors (Tok-Tok, Volcano
 * Born's red with its {3}{R}) states nothing the mana cost line does not.
 * Read from the face Forge built rather than from the script's text, because
 * a melded face or a copied face comes from another card's script.
 */
final class StatedColors {

    private StatedColors() {
    }

    /**
     * {@code face} with the colors {@code source} states, when it states
     * colors its mana cost does not give it; {@code face} itself otherwise.
     *
     * @param source the Forge face {@code face} was parsed from
     */
    static CardFace applyTo(CardFace face, ICardFace source) {
        ColorSet colors = source.getColor();
        if (colors.getColor() == ColorSet.fromManaCost(source.getManaCost()).getColor()) {
            return face;
        }
        return face.withColors(spelled(colors));
    }

    /**
     * The colors as a header value: their names in WUBRG order, lowercase and
     * space-separated, or {@code colorless} for none.
     */
    static String spelled(ColorSet colors) {
        List<String> names = new ArrayList<>();
        for (byte color : MagicColor.WUBRG) {
            if (colors.hasAnyColor(color)) {
                names.add(MagicColor.toLongString(color).toLowerCase(Locale.ROOT));
            }
        }
        return names.isEmpty() ? MagicColor.Constant.COLORLESS : String.join(" ", names);
    }
}
