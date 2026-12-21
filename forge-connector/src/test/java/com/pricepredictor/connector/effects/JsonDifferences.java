package com.pricepredictor.connector.effects;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * The paths, spelled {@code a.b[1].c}, at which two parsed JSON values
 * differ, for {@link ChangedMembers}: objects are compared member by member,
 * arrays of one length element by element, and anything else whole.
 */
final class JsonDifferences {

    private final List<String> paths = new ArrayList<>();

    private JsonDifferences() {
    }

    /** Where {@code was} and {@code is} differ, in the order met; the value itself is {@code <record>}. */
    static List<String> between(Object was, Object is) {
        JsonDifferences differences = new JsonDifferences();
        differences.compare(JsonPath.ROOT, new Versions(was, is));
        return differences.paths;
    }

    private void compare(JsonPath at, Versions versions) {
        if (versions.same()) {
            return;
        }
        if (versions.bothObjects()) {
            compareObjects(at, versions);
        } else if (versions.sameSizeArrays()) {
            compareArrays(at, versions);
        } else {
            paths.add(at.named());
        }
    }

    private void compareObjects(JsonPath at, Versions versions) {
        for (Object key : versions.keys()) {
            compare(at.member(key), versions.member(key));
        }
    }

    private void compareArrays(JsonPath at, Versions versions) {
        for (int i = 0; i < versions.size(); i++) {
            compare(at.element(i), versions.element(i));
        }
    }

    /** One value as it was and as it is. */
    private record Versions(Object was, Object is) {

        boolean same() {
            return Objects.equals(was, is);
        }

        boolean bothObjects() {
            return was instanceof Map && is instanceof Map;
        }

        boolean sameSizeArrays() {
            return was instanceof List<?> a && is instanceof List<?> b && a.size() == b.size();
        }

        /** Both objects' member names, the old object's first, each once. */
        Set<Object> keys() {
            Set<Object> keys = new LinkedHashSet<>(((Map<?, ?>) was).keySet());
            keys.addAll(((Map<?, ?>) is).keySet());
            return keys;
        }

        /** Both objects' member {@code key}. */
        Versions member(Object key) {
            return new Versions(((Map<?, ?>) was).get(key), ((Map<?, ?>) is).get(key));
        }

        /** The arrays' length, the same for both. */
        int size() {
            return ((List<?>) was).size();
        }

        /** Both arrays' element {@code index}. */
        Versions element(int index) {
            return new Versions(((List<?>) was).get(index), ((List<?>) is).get(index));
        }
    }

    /** Where in a parsed value a value sits; empty for the value itself. */
    private record JsonPath(String spelled) {

        static final JsonPath ROOT = new JsonPath("");

        JsonPath member(Object key) {
            return new JsonPath(spelled.isEmpty() ? String.valueOf(key) : spelled + "." + key);
        }

        JsonPath element(int index) {
            return new JsonPath(spelled + "[" + index + "]");
        }

        String named() {
            return spelled.isEmpty() ? "<record>" : spelled;
        }
    }
}
