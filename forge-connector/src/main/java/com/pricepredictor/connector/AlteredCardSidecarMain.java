package com.pricepredictor.connector;

import com.pricepredictor.connector.effects.SourceTree;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;

/**
 * CLI entry point writing a provenance sidecar beside every altered-card script.
 *
 * <p>Invoked by {@code python -m effects collect-altered-cards} after it has
 * generated the perturbed scripts and before it plays them. Separate from
 * {@link ConvertMain} because it writes sidecars <em>only</em>: an altered card has no
 * oracle text, so converting it to prose would put text in the corpus that no
 * card has (023 FR-056).
 *
 * <p>The sidecar has to come from this parser rather than from the Python
 * generator. A provenance key's {@code index_within_kind} is the trait's
 * position in Forge's own runtime trait list, and the collectors read that list
 * directly, so only the parser that builds it can number the traits the way a
 * record will name them.
 */
public class AlteredCardSidecarMain {

    private static final ToolMain.Flag ALTERED_CARDS_PATH = new ToolMain.Flag("--altered-cards-path");

    public static void main(String[] args) {
        ToolMain.guard(() -> work(args));
    }

    /** The worker itself; an exit it requests ends the process through {@link ToolMain#guard}. */
    static void work(String[] args) {
        String alteredCardsPath = ToolMain.args(args, Set.of(), ALTERED_CARDS_PATH)
                .require(ALTERED_CARDS_PATH);

        Path alteredCards = Path.of(alteredCardsPath);
        if (!Files.isDirectory(alteredCards)) {
            throw ToolMain.badConfig("No altered-card scripts at " + alteredCardsPath);
        }

        ToolMain.run(() -> {
            // Staged, not bare: the loadable list below has to be taken from a
            // card database that actually holds the altered cards, and it is the
            // same database a worker will build.
            ForgeEnvironmentInitializer.initialize(alteredCards);

            BatchConverter.BatchResult result = new BatchConverter().convert(
                    alteredCards, alteredCards, SourceTree.ALTERED_CARD_SCRIPTS, false);

            System.out.println("Altered-card sidecars written:");
            result.report(System.out, SourceTree.ALTERED_CARD_SCRIPTS);

            int loadable = writeLoadableNames(alteredCards);
            System.out.println(
                    "  Loadable:     " + loadable + " of " + result.totalFiles()
                            + " (written to " + LOADABLE_FILE + ")");
        });
    }

    /**
     * Where the names Forge's card database accepted are written, in the
     * altered-card tree (Python reads it as {@code collect_altered_cards.LOADABLE_FILE}).
     *
     * <p>Never a {@code .txt}: the whole tree is staged into Forge's
     * custom-cards directory on the next run, and Forge reads every
     * {@code .txt} there as a card script; a list of names has no
     * {@code Name:} line, and {@code StaticData} throws on it (FR-058b).
     */
    public static final String LOADABLE_FILE = "loadable.lst";

    /**
     * Write every altered-card name Forge's card database actually holds.
     *
     * <p>A perturbation can produce a script Forge declines to load — a
     * sub-ability that no longer resolves, a selector the parser rejects. The
     * script is still on disk and still has a sidecar, so nothing before this
     * point can tell the difference, and a deck built over the generated names
     * then carries cards no worker can materialize. A decks-only round refuses
     * such a deck outright rather than playing basics, so this is not a
     * rounding error: with even a modest share of altered cards unloadable, almost
     * every deck of 23 nonlands holds at least one and the round collects
     * nearly nothing while every worker dies on it.
     *
     * <p>The lookup is {@link DeckMaterializer#lookUp}, the one
     * {@code DeckMaterializer.resolve} uses, so a name on this list is a name
     * that will resolve there.
     *
     * @return how many of the altered-card scripts Forge accepted
     */
    private static int writeLoadableNames(Path alteredCards) throws java.io.IOException {
        java.util.List<String> accepted = new java.util.ArrayList<>();
        for (Path script : ScriptFiles.under(alteredCards)) {
            String name = ScriptHeader.of(Files.readAllLines(script)).name();
            if (name == null) {
                continue;
            }
            if (DeckMaterializer.lookUp(name).isPresent()) {
                accepted.add(name);
            }
        }
        java.util.Collections.sort(accepted);
        Files.write(alteredCards.resolve(LOADABLE_FILE), accepted);
        return accepted.size();
    }
}
