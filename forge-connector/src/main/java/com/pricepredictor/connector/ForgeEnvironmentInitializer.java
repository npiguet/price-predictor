package com.pricepredictor.connector;

import forge.gui.GuiBase;
import forge.model.FModel;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Shared Forge initialization — called by every entry point that reads Forge's
 * card database or plays games, and by tests.
 *
 * <p>Uses FModel.initialize() + GuiHeadless to set up the full Forge environment including
 * StaticData, AI subsystems, and the game rules engine. Auto-detects the Forge installation
 * by searching for a "forge" directory starting from the current working directory and walking
 * up to parent directories.
 */
public class ForgeEnvironmentInitializer {
    private static volatile boolean initialized = false;
    /** The arguments the first initialization ran with; a later call must match. */
    private static volatile String initializedWith = null;

    private static final String RES_SUBPATH = "forge-gui/res";
    private static final String GUI_SUBPATH = "forge-gui";

    public static synchronized void initialize() {
        initialize(null);
    }

    /**
     * {@link #initialize()} for a long-running worker, announced on
     * {@code log}: one line before, which a hung startup leaves last in the
     * log, and one after naming what the worker does next.
     */
    static void initializeWorker(java.io.PrintStream log, String nextStep) {
        initializeWorker(log, null, nextStep);
    }

    /**
     * As {@link #initializeWorker(java.io.PrintStream, String)}, registering
     * {@code alteredCardScripts} without staging them (see
     * {@link #initialize(Path, boolean)}), or nothing extra when it is null.
     */
    static void initializeWorker(java.io.PrintStream log, Path alteredCardScripts, String nextStep) {
        log.println("Initializing Forge environment...");
        initialize(alteredCardScripts, false);
        log.println("Forge initialized. " + nextStep);
    }

    /**
     * Initialize Forge, optionally loading an extra directory of card scripts.
     *
     * <p>Stage four's synthetic altered cards live in
     * {@code output/effects/altered-card-scripts/}, and Forge cannot see them
     * otherwise: it resolves only {@code forge-gui/res/cardsfolder} plus the
     * fixed {@code ForgeConstants.USER_CUSTOM_CARDS_DIR}, neither of which this
     * project writes to. Without this, {@code collect-altered-cards} could generate
     * perturbed scripts and never get one into a game.
     *
     * <p>The extra directory is staged into Forge's own custom-cards directory
     * rather than passed to the card reader, because the reader's source path
     * is a constant the engine resolves at class-init time. Staging is a copy,
     * so the altered-card tree stays the artifact the trainer and the encoder read.
     *
     * <p>Every staged name is also registered with {@code AlteredCardRegistry},
     * which is what makes an altered card's provenance keys name the
     * {@code altered-card-scripts} tree rather than {@code cardsfolder}. Registration
     * happens here because this is the last point at which the two are still
     * distinguishable — after {@code FModel.initialize} an altered card is an
     * ordinary card.
     *
     * @param extraCardSource an additional card-script directory, or null
     */
    public static synchronized void initialize(Path extraCardSource) {
        initialize(extraCardSource, true);
    }

    /**
     * As {@link #initialize(Path)}, but optionally skipping the copy.
     *
     * <p>{@code stage} exists because the custom-cards directory is a single
     * shared location and a collection run has a dozen workers starting at
     * once. Each copying thousands of scripts into it while the others walk it
     * during {@code FModel.initialize} is a plain race: a worker reads a
     * partial directory, its card database is missing altered cards the decks file
     * names, and every deck holding one is refused, reporting names as
     * unresolvable that are on disk the whole time.
     *
     * <p>So exactly one process stages: {@code AlteredCardSidecarMain}, which runs
     * to completion before the first worker starts. Workers pass
     * {@code false} and register only, which is all they need — registration
     * is what makes an altered card's provenance keys name the {@code
     * altered-card-scripts} tree, and the scripts themselves are already in place.
     *
     * @param stage whether to copy the scripts, or only register their names
     */
    public static synchronized void initialize(Path extraCardSource, boolean stage) {
        String arguments = describe(extraCardSource, stage);
        if (initialized) {
            requireSameArguments(arguments);
            return;
        }

        Path forgeDir = findForgeDir();
        Path forgeGuiDir = forgeDir.resolve(GUI_SUBPATH);

        // The GUI base comes first, staging second, FModel.initialize last, and
        // the window between the first two is exactly one class-init wide.
        // stageCustomCards resolves ForgeConstants.USER_CUSTOM_CARDS_DIR, and
        // ForgeConstants' static initializer calls
        // GuiBase.getInterface().getAssetsDir() -- so staging before this line
        // throws ExceptionInInitializerError on a null interface, and every
        // worker of an altered-card run dies at startup before playing a game.
        GuiBase.setInterface(new GuiHeadless(forgeGuiDir + File.separator));

        if (extraCardSource != null) {
            com.pricepredictor.connector.effects.AlteredCardRegistry
                    .registerAll(extraCardSource);
            if (stage) {
                stageCustomCards(extraCardSource);
            }
        }

        PinnedForgePreferences.requireNoForeignScripts(
                Path.of(forge.localinstance.properties.ForgeConstants.USER_CUSTOM_CARDS_DIR),
                Path.of(forge.localinstance.properties.ForgeConstants.USER_CUSTOM_TOKENS_DIR),
                STAGED_MANIFEST);
        PinnedForgePreferences.requireNoCustomEditions(
                Path.of(forge.localinstance.properties.ForgeConstants.USER_CUSTOM_EDITIONS_DIR));
        FModel.initialize(null, PinnedForgePreferences::apply);

        initialized = true;
        initializedWith = arguments;
    }

    /**
     * The preferences every worker runs with, for the run's status line and
     * manifest.
     */
    public static PinnedForgePreferences pinnedPreferences() {
        return PinnedForgePreferences.PINNED;
    }

    private static void requireSameArguments(String arguments) {
        if (!arguments.equals(initializedWith)) {
            throw new IllegalStateException(
                    "Forge is already initialized with " + initializedWith
                            + "; cannot initialize again with " + arguments);
        }
    }

    /** Staging means nothing without a source, so it is not part of the identity. */
    private static String describe(Path extraCardSource, boolean stage) {
        return extraCardSource == null
                ? "no extra card source"
                : "extra card source " + extraCardSource.toAbsolutePath().normalize()
                        + (stage ? " (staged)" : " (not staged)");
    }

    /**
     * Copy an extra card-script directory into Forge's custom-cards directory.
     *
     * <p>Must run <b>before</b> {@code FModel.initialize}: the card database is
     * read once at startup, and a script that appears afterwards is invisible
     * for the life of the JVM.
     */
    private static void stageCustomCards(Path source) {
        if (!Files.isDirectory(source)) {
            return;
        }
        Path target = Path.of(forge.localinstance.properties.ForgeConstants
                .USER_CUSTOM_CARDS_DIR);
        try {
            Files.createDirectories(target);
            int removed = clearPreviouslyStaged(target);
            java.util.List<String> staged = new java.util.ArrayList<>();
            for (Path script : ScriptFiles.under(source)) {
                Files.copy(
                        script, target.resolve(script.getFileName()),
                        java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                staged.add(script.getFileName().toString());
            }
            Files.write(target.resolve(STAGED_MANIFEST), staged);
            System.out.println(
                    "Staged " + staged.size() + " custom card scripts from "
                            + source + " into " + target
                            + (removed > 0
                               ? " (removed " + removed + " from a previous run)"
                               : ""));
        } catch (java.io.IOException e) {
            System.err.println(
                    "Could not stage custom cards from " + source + ": "
                            + e.getMessage() + "; altered cards will not load");
        }
    }

    /** Names the last staging copied in, so the next one can take them out. */
    // Deliberately not ".txt": this file lives in the directory Forge
    // reads card scripts from, and Forge reads every .txt in it. A list of
    // filenames has no Name: line, so CardRules comes out with a null
    // mainPart and StaticData throws while building the whole database --
    // one manifest killing every Forge startup on the machine.
    static final String STAGED_MANIFEST = ".staged-by-effects.list";

    /**
     * Remove what a previous staging left in Forge's custom-cards directory.
     *
     * <p>That directory is persistent and shared, so a staging that only ever
     * added to it would pile every altered-card run's scripts on top of the last's,
     * long after their altered-card trees are gone. A single malformed script among
     * them is not a skipped card: {@code StaticData}'s constructor throws on
     * it, so every Forge startup afterwards dies, including runs that have
     * nothing to do with altered cards.
     *
     * <p>Only files this code copied are removed, named by the manifest it
     * wrote. A card a person put there by hand is not ours to delete.
     *
     * @return how many files were removed
     */
    private static int clearPreviouslyStaged(Path target) throws java.io.IOException {
        Path manifest = target.resolve(STAGED_MANIFEST);
        if (!Files.isRegularFile(manifest)) {
            return 0;
        }
        int removed = 0;
        for (String name : Files.readAllLines(manifest)) {
            if (name.isBlank()) {
                continue;
            }
            if (Files.deleteIfExists(target.resolve(name))) {
                removed++;
            }
        }
        return removed;
    }

    public static Path findCardsFolder() {
        return findForgeDir().resolve(RES_SUBPATH).resolve("cardsfolder");
    }

    private static Path findForgeDir() {
        Path dir = Path.of("").toAbsolutePath();
        while (dir != null) {
            Path candidate = dir.resolve("forge").resolve(RES_SUBPATH);
            if (Files.isDirectory(candidate)) {
                return dir.resolve("forge");
            }
            dir = dir.getParent();
        }
        throw new IllegalStateException(
                "Could not find forge/" + RES_SUBPATH + " in any parent of " + Path.of("").toAbsolutePath());
    }
}
