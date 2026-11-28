package com.pricepredictor.connector;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The guard against a forgotten collection-version bump.
 *
 * <p>{@code effects.collection.version} in {@code forge-connector/pom.xml}
 * names what a collected record holds and how it is keyed; a records
 * directory holds one version and {@code build-corpus} refuses to mix two. A
 * change to what a record holds moves the expected outputs the golden and
 * characterization tests compare against, so this test keeps, in
 * {@value #RESOURCE}, the version beside a digest of those files: the digest
 * moving while the version stays is a forgotten bump.
 *
 * <p>The current version comes from the system property surefire sets from
 * the pom's property ({@code systemPropertyVariables}), so it is read under
 * {@code mvn test} without an install. Run with {@code -D}{@value #UPDATE_PROPERTY}
 * {@code =true} to rewrite the resource once the version is bumped.
 */
class CollectionVersionTest {

    static final String RESOURCE = "src/test/resources/collection-version.txt";

    private static final String VERSION_PROPERTY = "effects.collection.version";

    private static final String UPDATE_PROPERTY = "collection-version.update";

    private static final Path RESOURCES = Path.of("src/test/resources");

    /** The converted texts {@code BatchConverterTest} compares a conversion with. */
    private static final Path GOLDEN_EXPECTED = Path.of("golden-024/expected");

    /** The rendered records, snapshots, shards and keys the characterization tests compare. */
    private static final Path CHARACTERIZATION = Path.of("characterization");

    private static final String BUMP = "bump effects.collection.version in forge-connector/pom.xml";

    private static final String REWRITE = "rewrite " + RESOURCE + " (mvn test -Dtest=CollectionVersionTest -D"
            + UPDATE_PROPERTY + "=true)";

    @Test
    void theExpectedOutputsMoveOnlyWithTheCollectionVersion() throws IOException {
        Stamp current = new Stamp(currentVersion(), expectedOutputDigest());
        Stamp stored = Stamp.parse(Files.readString(Path.of(RESOURCE), StandardCharsets.UTF_8));
        if (current.equals(stored)) {
            return;
        }
        if (current.version().equals(stored.version())) {
            fail("the expected outputs the golden and characterization tests compare against moved ("
                    + stored.digest() + " -> " + current.digest() + ") while the collection version stayed "
                    + current.version() + ": what a record holds changed, so " + BUMP + " and " + REWRITE);
        }
        if (Boolean.getBoolean(UPDATE_PROPERTY)) {
            Files.writeString(Path.of(RESOURCE), current.render(), StandardCharsets.UTF_8);
            return;
        }
        fail(stored.digest().equals(current.digest())
                ? "the collection version moved (" + stored.version() + " -> " + current.version()
                        + ") while the expected outputs stayed: " + REWRITE + ", or revert the bump"
                : "the collection version moved (" + stored.version() + " -> " + current.version()
                        + ") with the expected outputs: " + REWRITE);
    }

    @Test
    void theDigestCoversEveryComparedOutput() throws IOException {
        List<Path> files = expectedOutputs();
        assertTrue(files.stream().anyMatch(path -> path.startsWith(GOLDEN_EXPECTED)), files.toString());
        assertTrue(files.stream().anyMatch(path -> path.startsWith(CHARACTERIZATION)), files.toString());
    }

    /** The pom's {@value #VERSION_PROPERTY}, as surefire hands it to this JVM. */
    private static String currentVersion() {
        String version = System.getProperty(VERSION_PROPERTY);
        if (version == null || !version.matches("[1-9][0-9]*")) {
            fail("no " + VERSION_PROPERTY + " system property (" + version + "): run this test "
                    + "under Maven, whose surefire sets it from forge-connector/pom.xml");
        }
        return version;
    }

    /**
     * sha256 over every expected output, by relative path (under
     * {@code src/test/resources}, {@code /}-separated, sorted) and content,
     * a text file's line endings normalised to {@code \n} so a checkout's
     * line-ending setting moves nothing.
     */
    static String expectedOutputDigest() throws IOException {
        MessageDigest digest = sha256();
        for (Path relative : expectedOutputs()) {
            byte[] content = normalised(relative, Files.readAllBytes(RESOURCES.resolve(relative)));
            String name = relative.toString().replace('\\', '/');
            digest.update((name + "\n" + content.length + "\n").getBytes(StandardCharsets.UTF_8));
            digest.update(content);
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    /**
     * The files the golden and characterization tests compare a run against,
     * relative to {@code src/test/resources}, sorted: every {@code .txt}
     * under {@code golden-024/expected} and every file in
     * {@code characterization}, each one a captured output.
     */
    static List<Path> expectedOutputs() throws IOException {
        List<Path> files = new ArrayList<>();
        try (Stream<Path> golden = Files.walk(RESOURCES.resolve(GOLDEN_EXPECTED))) {
            golden.filter(path -> path.toString().endsWith(".txt")).map(RESOURCES::relativize).forEach(files::add);
        }
        try (Stream<Path> characterization = Files.list(RESOURCES.resolve(CHARACTERIZATION))) {
            characterization.filter(Files::isRegularFile).map(RESOURCES::relativize).forEach(files::add);
        }
        files.sort((a, b) -> a.toString().replace('\\', '/').compareTo(b.toString().replace('\\', '/')));
        return files;
    }

    /** A text file's bytes with {@code \r\n} as {@code \n}; a gzip shard's as they are. */
    private static byte[] normalised(Path relative, byte[] content) {
        if (relative.toString().endsWith(".gz")) {
            return content;
        }
        return new String(content, StandardCharsets.UTF_8).replace("\r\n", "\n").getBytes(StandardCharsets.UTF_8);
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /** The resource's one line: {@code <version> <sha256>}. */
    record Stamp(String version, String digest) {

        static Stamp parse(String text) {
            String[] parts = text.strip().split(" ");
            if (parts.length != 2) {
                fail(RESOURCE + " holds no '<version> <sha256>' line: " + text);
            }
            return new Stamp(parts[0], parts[1]);
        }

        String render() {
            return version + " " + digest + "\n";
        }
    }
}
