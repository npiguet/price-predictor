package com.pricepredictor.connector;

import forge.card.ColorSet;
import forge.card.ICardFace;
import forge.card.MagicColor;
import forge.util.FileSection;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * The colors a Forge face states rather than takes from its mana cost: with
 * a {@code Colors:} line (a color indicator, a back face or a token with no
 * mana cost, Crimson Kobolds' red with its {0}) or with a
 * characteristic-defining ability that sets them (Ghostfire is colorless,
 * Transguild Courier is all colors).
 *
 * <p>Forge gives a face without a {@code Colors:} line the colors of its mana
 * cost, and applies a characteristic-defining {@code SetColor$} over them in
 * play, so a face whose colors differ from its cost's states them. A
 * statement that repeats the cost's colors (Tok-Tok, Volcano Born's red with
 * its {3}{R}) states nothing the mana cost line does not. Read from the face
 * Forge built rather than from the script's text, because a melded face or a
 * copied face comes from another card's script.
 */
final class StatedColors {

    private static final String CHARACTERISTIC_DEFINING = "CharacteristicDefining";
    private static final String SET_COLOR = "SetColor";
    private static final String ALL = "All";

    /**
     * The one {@code SetColor$} value that names no colors of its own: a
     * color chosen as the card becomes a commander (Clara Oswald, Faceless
     * One, The Prismatic Piper), which no card has outside that format, so
     * the card keeps its other colors.
     */
    private static final String CHOSEN_COLOR = "ChosenColor";

    private StatedColors() {
    }

    /**
     * {@code face} with the colors {@code source} states, when it states
     * colors its mana cost does not give it; {@code face} itself otherwise.
     *
     * @param source the Forge face {@code face} was parsed from
     */
    static CardFace applyTo(CardFace face, ICardFace source) {
        ColorSet colors = colorsOf(source);
        if (colors.getColor() == ColorSet.fromManaCost(source.getManaCost()).getColor()) {
            return face;
        }
        return face.withColors(spelled(colors));
    }

    /**
     * The face's colors: those a characteristic-defining ability sets, read
     * as Forge's {@code StaticAbilityContinuous} reads {@code SetColor$},
     * else those of its {@code Colors:} line or mana cost.
     */
    private static ColorSet colorsOf(ICardFace source) {
        for (String ability : source.getStaticAbilities()) {
            Map<String, String> params =
                    FileSection.parseToMap(ability, FileSection.DOLLAR_SIGN_KV_SEPARATOR);
            String set = params.get(SET_COLOR);
            if (set == null || set.equals(CHOSEN_COLOR)
                    || !"True".equals(params.get(CHARACTERISTIC_DEFINING))) {
                continue;
            }
            return set.equals(ALL) ? ColorSet.WUBRG : ColorSet.fromNames(set.split(" & "));
        }
        return source.getColor();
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
