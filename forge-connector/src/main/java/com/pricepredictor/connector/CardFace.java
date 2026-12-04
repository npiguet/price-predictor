package com.pricepredictor.connector;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * A card face owns its identity fields and abilities, and renders itself as output lines.
 *
 * @param colors the colors the face states rather than takes from its mana
 *               cost ({@link StatedColors}), spelled as
 *               {@link StatedColors#spelled} spells them; null when they are
 *               the mana cost's
 */
public record CardFace(
        String name,
        String manaCost,
        String types,
        String powerToughness,
        String loyalty,
        String defense,
        String text,
        List<Ability> abilities,
        String colors
) {

    public CardFace {
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("name must not be null or empty");
        }
        if (types == null || types.isEmpty()) {
            throw new IllegalArgumentException("types must not be null or empty");
        }
        Objects.requireNonNull(abilities, "abilities must not be null");
        abilities = List.copyOf(abilities);
    }

    /**
     * A face whose colors are its mana cost's: what the face parser builds,
     * the stated colors being added after ({@link StatedColors}).
     */
    public CardFace(String name, String manaCost, String types, String powerToughness,
                    String loyalty, String defense, String text, List<Ability> abilities) {
        this(name, manaCost, types, powerToughness, loyalty, defense, text, abilities, null);
    }

    /** This face with its abilities replaced. */
    public CardFace withAbilities(List<Ability> replacement) {
        return new CardFace(name, manaCost, types, powerToughness, loyalty, defense,
                text, replacement, colors);
    }

    /** This face with the colors it states rather than takes from its mana cost. */
    public CardFace withColors(String stated) {
        return new CardFace(name, manaCost, types, powerToughness, loyalty, defense,
                text, abilities, stated);
    }

    /**
     * Render this face one output line at a time, each line carrying the
     * ability that produced it — none for the header lines.
     *
     * <p>The converted file is these lines joined, so the sidecar's line
     * indices always describe the file that was actually written.
     *
     * @param face this face's ordinal within its card
     */
    public List<RenderedLine> renderLines(int face) {
        List<RenderedLine> lines = new ArrayList<>();
        addHeader(lines, face, "name", name);
        if (manaCost != null) addHeader(lines, face, "mana cost", manaCost);
        if (colors != null) addHeader(lines, face, "colors", colors);
        addHeader(lines, face, "types", types);
        if (powerToughness != null) {
            addHeader(lines, face, "power toughness", powerToughness);
        }
        if (loyalty != null) addHeader(lines, face, "loyalty", loyalty);
        if (defense != null) addHeader(lines, face, "defense", defense);
        if (text != null) addHeader(lines, face, "text", text);

        ActionCounter counter = new ActionCounter(0);
        for (Ability ability : abilities) {
            ability.appendBlock(counter, face, lines);
        }
        return lines;
    }

    private static void addHeader(
            List<RenderedLine> lines, int face, String label, String value) {
        RenderedLine.appendLine(lines, label + ": ", value,
                new RenderedLine.Origin(null, face));
    }
}
