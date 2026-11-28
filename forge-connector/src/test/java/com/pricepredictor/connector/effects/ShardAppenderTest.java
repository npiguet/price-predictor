package com.pricepredictor.connector.effects;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A failed append is cut back and the caller keeps its block for the next
 * try; a failed cut-back leaves the file in an unknown state, so the shard
 * is given up at the first failure rather than appended to again.
 */
class ShardAppenderTest {

    @TempDir
    Path tempDir;

    @Test
    void aFailedAppendIsCutBackAndSurfacesAsTheAppendsOwnFailure() throws IOException {
        Path shard = tempDir.resolve("shard.jsonl.gz");
        ShardAppender appender = new ShardAppender(shard);
        appender.append(new byte[] {1, 2, 3});
        appender.through((path, bytes) -> {
            Files.write(path, new byte[] {9, 9}, java.nio.file.StandardOpenOption.APPEND);
            throw new IOException("share dropped");
        });

        IOException failure = assertThrows(IOException.class, () -> appender.append(new byte[] {4, 5}));

        assertEquals("share dropped", failure.getMessage());
        assertEquals(3, Files.size(shard), "the partial write is cut off");
    }

    @Test
    void aFailedCutBackGivesUpAtTheFirstFailure() throws IOException {
        Path shard = tempDir.resolve("shard.jsonl.gz");
        ShardAppender appender = new ShardAppender(shard);
        appender.append(new byte[] {1, 2, 3});
        File file = shard.toFile();
        assertTrue(file.setReadOnly(), "the file can be made unwritable");
        try {
            RecordShardWriter.ShardUnwritable gaveUp = assertThrows(
                    RecordShardWriter.ShardUnwritable.class, () -> appender.append(new byte[] {4, 5}));

            assertTrue(gaveUp.getMessage().contains(shard.toString()), gaveUp.getMessage());
            assertTrue(gaveUp.getMessage().contains("cut back"), gaveUp.getMessage());
            assertEquals(1, gaveUp.getSuppressed().length, "the append's own failure is kept");
        } finally {
            assertTrue(file.setWritable(true));
        }
    }
}
