package com.pricepredictor.connector.json;

import java.util.HashMap;
import java.util.Map;

/**
 * Minimal reader for a flat JSON object whose values are strings, integers,
 * booleans or null — all the supervisor's pick response ever carries. Integers
 * come back as {@link Long}.
 *
 * <p>The reading half of {@link Json}, and as narrow as the one document it
 * reads: anything richer than a flat object is refused rather than half-read.
 */
public final class FlatJson {

    /** The characters a backslash escapes, other than {@code u}... */
    private static final String ESCAPED = "\"\\/nrtbf";

    /** ...and what each stands for, at the same index. */
    private static final String UNESCAPED = "\"\\/\n\r\t\b\f";

    private FlatJson() {
    }

    /** @throws IllegalArgumentException on anything that is not such an object */
    public static Map<String, Object> parse(String json) {
        return new Cursor(json).object();
    }

    /** A read position in the document being parsed. */
    private static final class Cursor {

        private final String json;
        private int at;

        Cursor(String json) {
            this.json = json;
        }

        Map<String, Object> object() {
            Map<String, Object> map = new HashMap<>();
            skipWs();
            if (atEnd() || json.charAt(at) != '{') {
                throw new IllegalArgumentException("expected '{'");
            }
            at++;
            skipWs();
            if (!atEnd() && json.charAt(at) == '}') {
                return map;
            }
            while (!atEnd()) {
                member(map);
                if (!nextMember()) {
                    break;
                }
            }
            return map;
        }

        /** One {@code "key": value} pair, put into {@code map}. */
        private void member(Map<String, Object> map) {
            skipWs();
            if (json.charAt(at) != '"') {
                throw new IllegalArgumentException("expected key string");
            }
            String key = string();
            skipWs();
            if (atEnd() || json.charAt(at) != ':') {
                throw new IllegalArgumentException("expected ':'");
            }
            at++;
            skipWs();
            map.put(key, value());
        }

        /** Past a comma, true; at the closing brace, false; anything else is refused. */
        private boolean nextMember() {
            skipWs();
            if (!atEnd() && json.charAt(at) == ',') {
                at++;
                return true;
            }
            if (!atEnd() && json.charAt(at) == '}') {
                return false;
            }
            throw new IllegalArgumentException("expected ',' or '}'");
        }

        private Object value() {
            return switch (json.charAt(at)) {
                case '"' -> string();
                case 't' -> literal("true", Boolean.TRUE);
                case 'f' -> literal("false", Boolean.FALSE);
                case 'n' -> literal("null", null);
                default -> number();
            };
        }

        private Long number() {
            int start = at;
            while (!atEnd() && isNumberChar(json.charAt(at))) {
                at++;
            }
            return Long.parseLong(json.substring(start, at));
        }

        private static boolean isNumberChar(char c) {
            return Character.isDigit(c) || c == '-' || c == '+';
        }

        /** {@code meaning}, once past {@code spelling}, which must start here. */
        private Object literal(String spelling, Object meaning) {
            if (!json.regionMatches(at, spelling, 0, spelling.length())) {
                throw new IllegalArgumentException("expected '" + spelling + "'");
            }
            at += spelling.length();
            return meaning;
        }

        /** A JSON string starting at its opening quote, read past its closing one. */
        private String string() {
            at++;  // opening quote
            StringBuilder out = new StringBuilder();
            while (!atEnd()) {
                char c = json.charAt(at++);
                if (c == '"') {
                    return out.toString();
                }
                out.append(c == '\\' ? escaped() : c);
            }
            throw new IllegalArgumentException("unterminated string");
        }

        /** The character an escape stands for, read past the escape. */
        private char escaped() {
            char e = json.charAt(at++);
            if (e == 'u') {
                char unit = (char) Integer.parseInt(json.substring(at, at + 4), 16);
                at += 4;
                return unit;
            }
            int index = ESCAPED.indexOf(e);
            return index < 0 ? e : UNESCAPED.charAt(index);
        }

        private void skipWs() {
            while (!atEnd() && Character.isWhitespace(json.charAt(at))) {
                at++;
            }
        }

        private boolean atEnd() {
            return at >= json.length();
        }
    }
}
