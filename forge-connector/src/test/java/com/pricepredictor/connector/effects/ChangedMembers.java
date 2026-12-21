package com.pricepredictor.connector.effects;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * What a regeneration of a {@link Characterization} expected file changed,
 * member by member: for each line that differs, the JSON paths whose values
 * differ (a line that is no JSON object is named whole), so a rewritten
 * expected file can be reviewed without reading 20 KB lines side by side.
 */
final class ChangedMembers {

    private ChangedMembers() {
    }

    static String report(String name, String before, String after) {
        List<String> old = before.lines().toList();
        List<String> now = after.lines().toList();
        StringBuilder report = new StringBuilder("characterization: " + name + " rewritten, "
                + old.size() + " -> " + now.size() + " lines");
        for (int i = 0; i < Math.max(old.size(), now.size()); i++) {
            String was = i < old.size() ? old.get(i) : null;
            String is = i < now.size() ? now.get(i) : null;
            if (!Objects.equals(was, is)) {
                report.append("\n  line ").append(i + 1).append(": ")
                        .append(String.join(", ", paths(was, is)));
            }
        }
        return report.toString();
    }

    /** The paths at which two versions of a line differ; either may be absent. */
    private static List<String> paths(String was, String is) {
        try {
            return JsonDifferences.between(parsed(was), parsed(is));
        } catch (AssertionError notJson) {
            return List.of("<whole line>");
        }
    }

    private static Object parsed(String line) {
        return line == null ? null : RecordLines.parse(line);
    }
}
