package com.pricepredictor.connector;

import forge.card.ColorSet;
import forge.card.ICardFace;
import forge.card.MagicColor;
import forge.util.FileSection;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * The colors a Forge face states rather than takes from its mana cost: with
 * a {@code Colors:} line (a color indicator, a back face or a token with no
 * mana cost, Crimson Kobolds' red with its {0}) or with a static ability
 * that sets them unconditionally: a characteristic-defining one (Ghostfire is
 * colorless, Transguild Courier is all colors) or one on the card itself that
 * functions in every zone (Fallaji Wayfarer is all colors, but its color
 * identity stays green).
 *
 * <p>Forge gives a face without a {@code Colors:} line the colors of its mana
 * cost, and applies such a {@code SetColor$} over them in play, so a face
 * whose colors differ from its cost's states them. A {@code SetColor$} under
 * a condition (threshold on Possessed Aven) or on other cards (an Aura's
 * enchanted creature) states no color of the face. A
 * statement that repeats the cost's colors (Tok-Tok, Volcano Born's red with
 * its {3}{R}) states nothing the mana cost line does not. Read from the face
 * Forge built rather than from the script's text, because a melded face or a
 * copied face comes from another card's script.
 */
final class StatedColors {

    private static final String CHARACTERISTIC_DEFINING = "CharacteristicDefining";
    private static final String SET_COLOR = "SetColor";
    private static final String ALL = "All";
    private static final String EFFECT_ZONE = "EffectZone";
    private static final String AFFECTED = "Affected";
    private static final String SELF = "Card.Self";

    /**
     * Every parameter an unconditional self {@code SetColor$} static has. Any
     * other parameter (a {@code Condition$}, an {@code IsPresent$}, a
     * {@code CheckSVar$}, a further effect) makes the static something more
     * than the card's color statement, so the face states no color from it.
     */
    private static final Set<String> SELF_COLOR_PARAMS = Set.of(
            "Mode", EFFECT_ZONE, AFFECTED, CHARACTERISTIC_DEFINING, SET_COLOR, "Description");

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
     * The face's colors: those an unconditional {@code SetColor$} static
     * sets, read as Forge's {@code StaticAbilityContinuous} reads it, else
     * those of its {@code Colors:} line or mana cost.
     */
    private static ColorSet colorsOf(ICardFace source) {
        for (String ability : source.getStaticAbilities()) {
            Map<String, String> params =
                    FileSection.parseToMap(ability, FileSection.DOLLAR_SIGN_KV_SEPARATOR);
            String set = params.get(SET_COLOR);
            if (setsNamedColors(set) && statesOwnColor(params)) {
                return set.equals(ALL) ? ColorSet.WUBRG : ColorSet.fromNames(set.split(" & "));
            }
        }
        return source.getColor();
    }

    /** Whether a {@code SetColor$} value names its colors rather than leaving them to a choice. */
    private static boolean setsNamedColors(String set) {
        return set != null && !set.equals(CHOSEN_COLOR);
    }

    /**
     * Whether a {@code SetColor$} static states its own card's colors: it is
     * characteristic-defining, or it affects only the card itself, functions
     * in every zone and has no parameter beyond {@link #SELF_COLOR_PARAMS}.
     */
    private static boolean statesOwnColor(Map<String, String> params) {
        if ("True".equals(params.get(CHARACTERISTIC_DEFINING))) {
            return true;
        }
        return SELF.equals(params.get(AFFECTED))
                && ALL.equals(params.get(EFFECT_ZONE))
                && SELF_COLOR_PARAMS.containsAll(params.keySet());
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
