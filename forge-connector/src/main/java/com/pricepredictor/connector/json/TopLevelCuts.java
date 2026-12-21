package com.pricepredictor.connector.json;

import java.util.ArrayList;
import java.util.List;

/**
 * The body of a written JSON array or object, cut at its top-level commas: a
 * left-to-right scan that skips strings and nesting, for {@link JsonParts}.
 */
final class TopLevelCuts {

    private final String body;
    private final List<String> parts = new ArrayList<>();
    private int depth;
    private boolean inString;
    private int start;

    private TopLevelCuts(String body) {
        this.body = body;
    }

    /** {@code body} cut at every comma outside a string and outside any nesting. */
    static List<String> of(String body) {
        TopLevelCuts cuts = new TopLevelCuts(body);
        for (int i = 0; i < body.length(); i++) {
            i = cuts.step(i);
        }
        return cuts.parts();
    }

    /** Read the character at {@code i}; returns the index of the last one read. */
    private int step(int i) {
        char c = body.charAt(i);
        if (inString) {
            return stepInString(c, i);
        }
        switch (c) {
            case '"' -> inString = true;
            case '[', '{' -> depth++;
            case ']', '}' -> depth--;
            case ',' -> cutAtTopLevel(i);
            default -> {
            }
        }
        return i;
    }

    private int stepInString(char c, int i) {
        if (c == '\\') {
            return i + 1;
        }
        if (c == '"') {
            inString = false;
        }
        return i;
    }

    private void cutAtTopLevel(int comma) {
        if (depth == 0) {
            parts.add(body.substring(start, comma).strip());
            start = comma + 1;
        }
    }

    /** The parts cut, the last one included; none for an empty body. */
    private List<String> parts() {
        String last = body.substring(start).strip();
        if (!last.isEmpty() || !parts.isEmpty()) {
            parts.add(last);
        }
        return parts;
    }
}
