package com.pricepredictor.connector;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads a pod table's lines into {@link PodTableIndex.DrafterEntry} values; the
 * format is described on {@link PodTableIndex}.
 */
final class PodTableParser {

    private PodTableParser() {
    }

    /** Every non-blank line of {@code podsFile}, parsed, in file order. */
    static List<PodTableIndex.DrafterEntry> parse(Path podsFile) throws IOException {
        List<PodTableIndex.DrafterEntry> entries = new ArrayList<>();
        for (String line : CorpusFiles.nonBlankLines(podsFile)) {
            entries.add(parseLine(line));
        }
        return entries;
    }

    private static PodTableIndex.DrafterEntry parseLine(String line) {
        String[] parts = line.split(CardNameList.FIELD_SEPARATOR, 5);
        if (parts.length < 5) {
            throw new IllegalArgumentException(
                    "pod table line needs 5 ';'-separated fields, got " + parts.length + ": " + line);
        }
        PodTableIndex.DrafterEntryKind kind;
        try {
            kind = WireNamed.fromWireName(PodTableIndex.DrafterEntryKind.class, parts[3]);
        } catch (IllegalArgumentException e) {
            // Worded for whoever wrote the table, not in the generic lookup's
            // terms: the operator fixes a pod table line, not an enum.
            throw new IllegalArgumentException(
                    "drafter entry kind must be 'deck' or 'pool', got '" + parts[3] + "': " + line, e);
        }
        return new PodTableIndex.DrafterEntry(
                parts[0], parts[1], parts[2], kind, CardNameList.parse(parts[4]));
    }
}
