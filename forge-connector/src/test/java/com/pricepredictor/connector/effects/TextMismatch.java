package com.pricepredictor.connector.effects;

/**
 * An expected text and the actual one that differs from it, for
 * {@link Characterization}'s failure messages.
 *
 * @param name what the texts are, as the message names them
 */
record TextMismatch(String name, String expected, String actual) {

    /** Characters either side of the first difference shown on a mismatch. */
    private static final int CONTEXT = 160;

    /** Where the two texts first part, with the characters around it from each. */
    String describe() {
        int at = firstDifference();
        int line = 1;
        int lineStart = 0;
        for (int i = 0; i < at; i++) {
            if (expected.charAt(i) == '\n') {
                line++;
                lineStart = i + 1;
            }
        }
        return name + " differs at offset " + at + " (line " + line + ", column "
                + (at - lineStart + 1) + "); expected " + expected.length()
                + " chars, got " + actual.length()
                + "\n  expected: " + excerpt(expected, at)
                + "\n  actual:   " + excerpt(actual, at);
    }

    private int firstDifference() {
        int at = 0;
        int shorter = Math.min(expected.length(), actual.length());
        while (at < shorter && expected.charAt(at) == actual.charAt(at)) {
            at++;
        }
        return at;
    }

    /** The characters of {@code text} around offset {@code at}, the offset marked. */
    static String excerpt(String text, int at) {
        int from = Math.max(0, at - CONTEXT);
        int to = Math.min(text.length(), at + CONTEXT);
        return (from > 0 ? "..." : "") + oneLine(text.substring(from, at))
                + " >>>" + oneLine(text.substring(at, to)) + (to < text.length() ? "..." : "");
    }

    private static String oneLine(String text) {
        return text.replace("\n", "\\n");
    }
}
