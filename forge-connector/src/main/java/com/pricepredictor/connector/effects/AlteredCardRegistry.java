package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ScriptFiles;
import com.pricepredictor.connector.ScriptHeader;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * The synthetic altered-card names staged into this JVM.
 *
 * <p>A provenance key names the converted tree its script came from, and the
 * runtime has no other way to tell an altered card from a printed card: an altered card is
 * an ordinary non-token {@code Card} once Forge has loaded it, so
 * {@link ScriptLocator} would key it under {@code cardsfolder/} and the Python
 * reader would look for a sidecar that does not exist there. Registering the
 * names at staging time is what makes the key say {@code altered-card-scripts/}.
 *
 * <p>Populated by {@code ForgeEnvironmentInitializer} before
 * {@code FModel.initialize}, and empty in every run that stages no altered cards —
 * so a worker that never saw an altered card behaves exactly as it does with no registry.
 */
public final class AlteredCardRegistry {

    private AlteredCardRegistry() {
    }

    private static final Set<String> NAMES =
            Collections.newSetFromMap(new ConcurrentHashMap<>());

    /** Register every card name declared by a {@code .txt} script under {@code source}. */
    public static void registerAll(Path source) {
        if (!Files.isDirectory(source)) {
            return;
        }
        try {
            for (Path script : ScriptFiles.under(source)) {
                register(nameOf(script));
            }
        } catch (IOException e) {
            System.err.println(
                    "Could not read altered card names from " + source + ": "
                            + e.getMessage() + "; altered-card records will be keyed "
                            + "under " + SourceTree.CARDSFOLDER.wireName());
        }
    }

    private static void register(String cardName) {
        if (cardName != null && !cardName.isEmpty()) {
            NAMES.add(cardName);
        }
    }

    /**
     * Forget names registered here: for a test, which shares this JVM-wide
     * set with every test after it, to put it back as it found it.
     */
    static void forget(String... cardNames) {
        for (String name : cardNames) {
            NAMES.remove(name);
        }
    }

    public static boolean isAlteredCard(String cardName) {
        return cardName != null && NAMES.contains(cardName);
    }

    /** The {@code Name:} a Forge source script declares, or null. */
    private static String nameOf(Path script) {
        try {
            return ScriptHeader.of(Files.readAllLines(script)).name();
        } catch (IOException | RuntimeException e) {
            // A script that cannot be read cannot be staged either, so the
            // registry simply does not learn its name.
        }
        return null;
    }
}
