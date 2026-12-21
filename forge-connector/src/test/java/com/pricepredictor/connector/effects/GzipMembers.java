package com.pricepredictor.connector.effects;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * A shard's bytes split into its gzip members, each decompressed to its text,
 * for {@link Characterization}'s shard comparison.
 *
 * <p>{@link RecordShardWriter}'s members carry java.util.zip's fixed ten-byte
 * header (no name, no extra field) and an eight-byte trailer.
 */
final class GzipMembers {

    private static final int HEADER = 10;

    private static final int TRAILER = 8;

    private GzipMembers() {
    }

    /** The blocks the writer flushed, in order. A cut member throws. */
    static List<String> of(byte[] shard) {
        List<String> members = new ArrayList<>();
        int at = 0;
        while (at < shard.length) {
            if (!plainHeaderAt(shard, at)) {
                fail("no plain gzip member header at offset " + at);
            }
            Inflater inflater = new Inflater(true);
            inflater.setInput(shard, at + HEADER, shard.length - at - HEADER);
            String text = inflate(inflater, at);
            at = shard.length - inflater.getRemaining() + TRAILER;
            inflater.end();
            members.add(text);
        }
        return members;
    }

    private static boolean plainHeaderAt(byte[] shard, int at) {
        return shard.length - at >= HEADER + TRAILER
                && (shard[at] & 0xff) == 0x1f && (shard[at + 1] & 0xff) == 0x8b
                && shard[at + 3] == 0;
    }

    /** The member {@code inflater} is fed, starting at offset {@code at}, as text. */
    private static String inflate(Inflater inflater, int at) {
        ByteArrayOutputStream text = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        try {
            while (!inflater.finished()) {
                int n = inflater.inflate(buffer);
                if (n == 0 && starved(inflater)) {
                    fail("a cut gzip member at offset " + at);
                }
                text.write(buffer, 0, n);
            }
        } catch (DataFormatException e) {
            fail("a corrupt gzip member at offset " + at + ": " + e.getMessage());
        }
        return text.toString(StandardCharsets.UTF_8);
    }

    private static boolean starved(Inflater inflater) {
        return inflater.needsInput() || inflater.needsDictionary();
    }
}
