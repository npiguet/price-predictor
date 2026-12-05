package com.pricepredictor.connector;

import forge.game.spellability.Spell;
import forge.localinstance.properties.ForgePreferences;
import forge.localinstance.properties.ForgePreferences.FPref;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * The Forge user preferences that change what a game or a conversion
 * produces, pinned to fixed values instead of read from the machine's Forge
 * profile.
 *
 * <p>The values are applied through {@code FModel.initialize}'s
 * preference-adjusting hook, which runs right after the preferences load and
 * before anything reads them: the language reaches the {@code Localizer} and
 * the card translation, and the mulligan rule, filtered hands and performance
 * mode reach the card database and {@code Spell} from the pinned object, as
 * do the two card-loading switches: with {@code loadNonlegalCards} false the
 * card database drops the silver-border and funny cards, with
 * {@code loadUnknownCards} false it drops the scripts no edition lists. The
 * profile file is never written.
 *
 * @param mulliganRule      the mulligan rule's name
 * @param filteredHands     whether opening hands are smoothed
 * @param performanceMode   whether {@code Spell} skips some replacement checks
 * @param uiLanguage        the language of engine-generated text
 * @param loadNonlegalCards whether silver-border and funny cards stay in the card database
 * @param loadUnknownCards  whether scripts in no edition stay in the card database
 */
public record PinnedForgePreferences(
        String mulliganRule, boolean filteredHands, boolean performanceMode,
        String uiLanguage, boolean loadNonlegalCards, boolean loadUnknownCards) {

    /** The archive Forge's card reader opens in a script directory, beside its loose scripts. */
    private static final String CARDS_ZIP = "cardsfolder.zip";

    /** The values every worker runs with. */
    public static final PinnedForgePreferences PINNED =
            new PinnedForgePreferences("London", false, false, "en-US", true, true);

    /** Overwrite the pinned preferences in memory; the file is not saved. */
    public static Void apply(ForgePreferences preferences) {
        preferences.setPref(FPref.MULLIGAN_RULE, PINNED.mulliganRule);
        preferences.setPref(FPref.FILTERED_HANDS, String.valueOf(PINNED.filteredHands));
        preferences.setPref(FPref.PERFORMANCE_MODE, String.valueOf(PINNED.performanceMode));
        preferences.setPref(FPref.UI_LANGUAGE, PINNED.uiLanguage);
        preferences.setPref(FPref.UI_LOAD_NONLEGAL_CARDS, String.valueOf(PINNED.loadNonlegalCards));
        preferences.setPref(FPref.UI_LOAD_UNKNOWN_CARDS, String.valueOf(PINNED.loadUnknownCards));
        return null;
    }

    /** The values the engine holds now, as read back after initialization. */
    public static PinnedForgePreferences inEffect() {
        forge.StaticData data = forge.StaticData.instance();
        ForgePreferences preferences = forge.model.FModel.getPreferences();
        return new PinnedForgePreferences(
                data.getMulliganRule().name(), data.getFilteredHandsEnabled(),
                Spell.isPerformanceMode(), preferences.getPref(FPref.UI_LANGUAGE),
                preferences.getPrefBoolean(FPref.UI_LOAD_NONLEGAL_CARDS),
                preferences.getPrefBoolean(FPref.UI_LOAD_UNKNOWN_CARDS));
    }

    /**
     * Refuse to start while a custom card or token directory holds a script
     * this project did not stage, or a {@code cardsfolder.zip}: Forge reads
     * every script there (and the zip's entries) into the card database, so
     * one the user put there changes the cards of every run. Scripts named by
     * {@code stagedManifest} (the altered-card staging, copied flat into the
     * directory) are ours; one of the same name in a subdirectory is not.
     */
    static void requireNoForeignScripts(Path cardsDir, Path tokensDir, String stagedManifest) {
        for (Path dir : List.of(cardsDir, tokensDir)) {
            List<Path> foreign = foreignScripts(dir, stagedManifest);
            if (!foreign.isEmpty()) {
                throw new IllegalStateException(
                        "Forge's custom directory " + dir + " holds " + foreign.size()
                                + " script(s) not staged by this project (first: "
                                + dir.relativize(foreign.get(0)) + "); they would join the card "
                                + "database of every run. Move them out of the directory.");
            }
        }
    }

    /**
     * Refuse to start while the custom editions directory holds a file: Forge
     * appends every edition there to the real ones, and one such edition
     * becomes a set the sealed pool generator may draw from.
     */
    static void requireNoCustomEditions(Path editionsDir) {
        List<Path> editions = regularFilesUnder(editionsDir);
        if (!editions.isEmpty()) {
            throw new IllegalStateException(
                    "Forge's custom editions directory " + editionsDir + " holds " + editions.size()
                            + " file(s) (first: " + editionsDir.relativize(editions.get(0))
                            + "); each would become a set of every run. Move them out of the directory.");
        }
    }

    private static List<Path> foreignScripts(Path dir, String stagedManifest) {
        if (!Files.isDirectory(dir)) {
            return List.of();
        }
        try {
            Set<String> staged = new HashSet<>();
            Path manifest = dir.resolve(stagedManifest);
            if (Files.isRegularFile(manifest)) {
                staged.addAll(Files.readAllLines(manifest));
            }
            List<Path> foreign = new ArrayList<>(ScriptFiles.textFilesUnder(dir).stream()
                    .filter(p -> !staged.contains(dir.relativize(p).toString()))
                    .toList());
            Path zip = dir.resolve(CARDS_ZIP);
            if (Files.exists(zip)) {
                foreign.add(zip);
            }
            return foreign;
        } catch (IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

    private static List<Path> regularFilesUnder(Path dir) {
        if (!Files.isDirectory(dir)) {
            return List.of();
        }
        try (var paths = Files.walk(dir)) {
            return paths.filter(Files::isRegularFile).toList();
        } catch (IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }
}
