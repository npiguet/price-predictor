package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import com.pricepredictor.connector.AlteredCardSidecarMain;
import forge.game.card.Card;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Which converted tree an altered card's provenance keys name.
 *
 * <p>A staged altered card is an ordinary non-token card by the time Forge has
 * loaded it, so nothing on the card itself says it is synthetic. Registering
 * the staged names is the only thing that keeps an altered card's records keyed under
 * {@code altered-card-scripts/} — keyed under {@code cardsfolder/} they would name a
 * sidecar that does not exist, and the reader fails loudly on a corpus that is
 * in fact correct.
 */
@ExtendWith(ForgeExtension.class)
class AlteredCardRegistryTest {

    // The registry is JVM-wide, so each test names its altered cards uniquely, and
    // every name registered here is forgotten after each test: Echo Tracer is
    // a real card, which a later test's records would otherwise key under
    // altered-card-scripts/.
    @org.junit.jupiter.api.AfterEach
    void forgetTheAlteredCards() {
        AlteredCardRegistry.forget("Lightning Bolt Altered 0", "Shock Altered 1", "Bolt Altered 2",
                "Lonely Altered 3", "Lightning Bolt Altered 4", "Echo Tracer",
                "Sidecar Not A Script", "Listed Not A Script");
    }

    @Test
    void anUnregisteredNameIsNotAnAlteredCard() {
        assertFalse(AlteredCardRegistry.isAlteredCard("Lightning Bolt"));
    }

    @Test
    void registrationReadsTheNameLineOfEveryScript(@TempDir Path dir)
            throws IOException {
        write(dir, "lightning_bolt_altered_0.txt", "Lightning Bolt Altered 0");
        write(dir, "shock_altered_1.txt", "Shock Altered 1");

        AlteredCardRegistry.registerAll(dir);

        assertTrue(AlteredCardRegistry.isAlteredCard("Lightning Bolt Altered 0"));
        assertTrue(AlteredCardRegistry.isAlteredCard("Shock Altered 1"));
        assertFalse(AlteredCardRegistry.isAlteredCard("Lightning Bolt"));
    }

    @Test
    void aNonScriptFileIsIgnored(@TempDir Path dir) throws IOException {
        write(dir, "bolt_altered_2.txt", "Bolt Altered 2");
        // The extension tells a script from these two: each holds a Name: line.
        Files.writeString(dir.resolve("bolt_altered_2.provenance.json"),
                "Name:Sidecar Not A Script\n");
        Files.writeString(dir.resolve(AlteredCardSidecarMain.LOADABLE_FILE),
                "Name:Listed Not A Script\n");
        // And a .txt naming no card, as gen-2's loadable.txt was, is no script.
        Files.writeString(dir.resolve("loadable.txt"), "Bolt Altered 2\nOld Listed Name\n");

        AlteredCardRegistry.registerAll(dir);

        assertTrue(AlteredCardRegistry.isAlteredCard("Bolt Altered 2"));
        assertFalse(AlteredCardRegistry.isAlteredCard("Listed Not A Script"));
        assertFalse(AlteredCardRegistry.isAlteredCard("Sidecar Not A Script"));
        assertFalse(AlteredCardRegistry.isAlteredCard("Old Listed Name"));
        assertTrue(com.pricepredictor.connector.ScriptFiles.under(dir).stream()
                        .noneMatch(path -> path.getFileName().toString().startsWith("loadable")),
                "the loadable list is never a script to stage");
    }

    @Test
    void aMissingOrNonDirectorySourceRegistersNothing(@TempDir Path dir) throws IOException {
        write(dir, "lonely.txt", "Lonely Altered 3");

        AlteredCardRegistry.registerAll(dir.resolve("absent"));
        // A script file is not a tree to walk, even though it holds a name.
        AlteredCardRegistry.registerAll(dir.resolve("lonely.txt"));

        assertFalse(AlteredCardRegistry.isAlteredCard("Lonely Altered 3"));
    }

    @Test
    void aRegisteredAlteredCardsKeyNamesTheAlteredCardTree(@TempDir Path dir)
            throws IOException {
        write(dir, "lightning_bolt_altered_4.txt", "Lightning Bolt Altered 4");
        AlteredCardRegistry.registerAll(dir);
        Card alteredCard = new Card(TestCards.nextCardId(), TestCards.game());
        alteredCard.setName("Lightning Bolt Altered 4");

        assertEquals("altered-card-scripts/lightning_bolt_altered_4.txt",
                ScriptLocator.scriptFileOf(alteredCard));
    }

    /**
     * FR-039: a face-down altered card shows no name, so its key is read from the
     * name its rules declare, and still names the altered-card tree. A real morph
     * stands in for the staged altered card: what is under test is the name lookup;
     * the name is forgotten after the test.
     */
    @Test
    void aFaceDownAlteredCardsKeyStillNamesTheAlteredCardTree(@TempDir Path dir)
            throws IOException {
        write(dir, "echo_tracer.txt", "Echo Tracer");
        AlteredCardRegistry.registerAll(dir);
        Card alteredCard = TestCards.build("Echo Tracer");
        alteredCard.turnFaceDown(true);

        assertFalse("Echo Tracer".equals(alteredCard.getName()), "face down, it shows no name");
        assertEquals("altered-card-scripts/echo_tracer.txt", ScriptLocator.scriptFileOf(alteredCard));
    }

    private static void write(Path dir, String file, String name)
            throws IOException {
        Files.writeString(
                dir.resolve(file),
                "Name:" + name + "\nManaCost:R\nTypes:Instant\n"
                        + "A:SP$ DealDamage | Cost$ R | ValidTgts$ Any | NumDmg$ 7\n");
    }
}
