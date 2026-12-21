package com.pricepredictor.connector.json;

import com.pricepredictor.connector.WireNamed;

import java.util.Map;
import java.util.StringJoiner;
import java.util.function.Function;

/**
 * Minimal JSON writing for every JSON document the workers emit: the provenance
 * sidecars, the effect-record shards, the draft transcripts and pick requests,
 * the castability verdicts and the keyword definitions.
 *
 * <p>Hand-written because no JSON library is a dependency of this module. The
 * fat JAR bundles minlog and the third-party jars Forge's own classes need at
 * runtime (Guava, commons-lang3, Sentry, JGraphT and the rest the pom lists),
 * and the connector touches those only where Forge's API hands it their types;
 * a JSON codec buried inside one of them is that dependency's internal, not an
 * API to bind an append-only corpus's spelling to. The formats are small and
 * fully under our control, so a library would be a new bundled dependency for
 * no benefit.
 *
 * <p>Reading is the Python side's job for everything written here. The one
 * document a worker reads, the supervisor's flat pick response, goes through
 * {@link FlatJson}.
 */
public final class Json {

    private Json() {
    }

    /** The characters written as a backslash and a letter... */
    private static final String SHORT_ESCAPED = "\"\\\n\r\t\b\f";

    /** ...and the letter each is written with, at the same index. */
    private static final String SHORT_ESCAPES = "\"\\nrtbf";

    /** A JSON string literal, or {@code null} for a null input. */
    public static String string(String value) {
        if (value == null) return "null";
        StringBuilder sb = new StringBuilder(value.length() + 2);
        sb.append('"');
        for (int i = 0; i < value.length(); i++) {
            appendEscaped(sb, value.charAt(i));
        }
        return sb.append('"').toString();
    }

    /** {@code c} as it is spelled inside a string literal. */
    private static void appendEscaped(StringBuilder sb, char c) {
        int shortEscape = SHORT_ESCAPED.indexOf(c);
        if (shortEscape >= 0) {
            sb.append('\\').append(SHORT_ESCAPES.charAt(shortEscape));
        } else if (c < 0x20) {
            sb.append(String.format("\\u%04x", (int) c));
        } else {
            sb.append(c);
        }
    }

    /** A JSON array of strings. */
    public static String stringArray(Iterable<String> values) {
        return array(values, Json::string);
    }

    /**
     * A JSON array of {@code items}, in iteration order, each rendered to
     * JSON by {@code render}.
     */
    public static <T> String array(Iterable<T> items, Function<? super T, String> render) {
        StringJoiner joiner = new StringJoiner(",", "[", "]");
        for (T item : items) {
            joiner.add(render.apply(item));
        }
        return joiner.toString();
    }

    /**
     * Any value as JSON: null as JSON {@code null}, a boolean or number bare,
     * a {@link WireNamed} member as the string literal of its wire name, a map
     * as an object in its own iteration order, an iterable as an array, and
     * anything else as the string literal of its {@code String.valueOf}.
     *
     * <p>Dedup hashes the rendered bytes, so this one spelling is what makes
     * two reports of the same value the same event. A vocabulary member is
     * spelled by its wire name here rather than at each call site because the
     * fallback would otherwise write its Java constant name, a spelling every
     * reader refuses, wherever a caller forgot to convert it.
     */
    public static String value(Object value) {
        if (value == null) {
            return "null";
        }
        if (isBare(value)) {
            return String.valueOf(value);
        }
        if (value instanceof Map<?, ?> map) {
            return fieldsOf(map);
        }
        if (value instanceof Iterable<?> items) {
            return array(items, Json::value);
        }
        return string(text(value));
    }

    /** Whether {@code value} is written bare: a boolean or a number. */
    private static boolean isBare(Object value) {
        return value instanceof Boolean || value instanceof Number;
    }

    /** {@code map} as an object, its keys spelled as {@link #text} spells them. */
    private static String fieldsOf(Map<?, ?> map) {
        ObjectWriter object = object();
        for (Map.Entry<?, ?> entry : map.entrySet()) {
            object.value(text(entry.getKey()), entry.getValue());
        }
        return object.render();
    }

    /** A non-null scalar's spelling: its wire name if it has one. */
    private static String text(Object value) {
        return value instanceof WireNamed named ? named.wireName() : String.valueOf(value);
    }

    /** An empty object, for fields added one at a time. */
    public static ObjectWriter object() {
        return new ObjectWriter();
    }

    /**
     * A JSON object whose fields render in the order they are added.
     *
     * <p>The order is part of the record contract, so the writer never sorts
     * and never drops a field: a null passed to {@link #value} is written as
     * JSON {@code null}.
     */
    public static final class ObjectWriter {

        private final StringJoiner fields = new StringJoiner(",", "{", "}");

        private ObjectWriter() {
        }

        /** A field whose value is already rendered JSON. */
        public ObjectWriter raw(String name, String json) {
            fields.add(string(name) + ":" + json);
            return this;
        }

        /** A field rendered by {@link Json#value}. */
        public ObjectWriter value(String name, Object value) {
            return raw(name, Json.value(value));
        }

        public String render() {
            return fields.toString();
        }
    }
}
