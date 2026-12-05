package com.pricepredictor.connector;

import com.pricepredictor.connector.effects.CollectionCaps;
import com.pricepredictor.connector.effects.AttributionMode;
import com.pricepredictor.connector.effects.GameRecording;
import com.pricepredictor.connector.effects.PatchHooks;
import com.pricepredictor.connector.effects.RecordShardWriter;
import com.pricepredictor.connector.effects.ShardId;
import com.pricepredictor.connector.effects.directed.DirectedRules;

import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.TreeMap;

/**
 * Match worker entry point.
 *
 * <p>Initializes the Forge environment, then plays matches via {@link MatchGenerator}
 * until it is stopped, appending each match's outcome to the shared output file and,
 * with {@code -Deffect.records.dir} set, its effect records to a shard of its own.
 *
 * <p>System properties every run sets:
 * <ul>
 *   <li>{@code -Doutput.file=<path>} — where to append match-outcome lines. Absent with
 *       {@code -Deffect.records.dir} set, the worker runs records-only and constructs
 *       neither sealed writer.</li>
 *   <li>{@code -Dmatch.run.id=<UUID>} — supervisor-generated run ID written on every match.</li>
 * </ul>
 *
 * <p>Optional system properties (configure side-A / side-B sources):
 * <ul>
 *   <li>{@code -Dside.a.decks.file=<path>} — sample deck A from this generated-decks
 *       file instead of using the 4 Forge build methods on side A. The build method for
 *       each generated deck is read from the deck file's first column
 *       ({@code LABEL} field set by {@code build-decks --label}).</li>
 *   <li>{@code -Dside.b.decks.file=<path>} — additionally allow deck B to be
 *       sampled from this generated-decks file (the 4 Forge build methods are still
 *       used). Weight controlled by {@code -Dside.b.decks.weight}.</li>
 *   <li>{@code -Dside.b.decks.weight=<int>} — weight of the file-sampled side-B
 *       method relative to the 4 Forge build methods (which carry total weight 10).
 *       Default 4. Only meaningful when {@code -Dside.b.decks.file} is also set.</li>
 *   <li>{@code -Dsealed.decks.only=true} — force side B to always sample the
 *       decks file instead of rolling the 4 Forge build methods; deck A already
 *       comes from the file whenever {@code -Dside.a.decks.file} is set. For
 *       decks (coverage, altered card) that belong to no set and carry a sentinel
 *       set code the Forge-method branch would fail to resolve against
 *       Forge's booster/edition tables. Default {@code false}. See
 *       {@link MatchGenerator#rollIsFileSample()}.</li>
 *   <li>{@code -Dmatch.best.of=<N>} — number of games per match (default 7). Must be a
 *       positive odd integer; any size is valid (Bo1, Bo3, Bo7, Bo17, …).</li>
 *   <li>{@code -Deffect.random.player.share=<F>} and
 *       {@code -Deffect.random.player.probability=<P>} — in a share {@code F} of
 *       matches, one player chosen per match is a {@link RandomPlayerController}
 *       that draws uniformly from the legal options with probability {@code P}
 *       at each decision point (024 FR-021). Such a match writes effect records
 *       and its progress line, never a sealed row (024 FR-025). Read with the
 *       other {@code effect.*} caps; echoed at startup when the share is
 *       above zero.</li>
 *   <li>{@code -Deffect.count.dropped.events=true} — after each game, append
 *       the counts of its events that reached no record, by event type and
 *       engine phase, to {@code {run_id}.{worker}-{lifetime}.dropped-events.tsv}
 *       beside the shard, for the supervisor to sum when the run ends
 *       (FR-041). Default {@code false}; echoed at startup when set.</li>
 *   <li>{@code -Dsealed.progress.file=<path>} — when set, one line is appended
 *       to this file per completed match via {@link ProgressWriter}, so a
 *       caller that never touches {@code output.file} (records-only mode) can
 *       still bound a run by counting matches played. Written unconditionally
 *       — independent of {@link WorkerConfig#recordsOnly()} and of the
 *       {@link SealedCorpus} — because a progress tally is not a corpus and must not ride
 *       the gate that keeps records-only mode out of one.</li>
 * </ul>
 *
 * <p>The worker plays until the supervisor ends it. With {@code -Dworker.stop.file} or
 * {@code -Dworker.recycle.seconds} set it stops itself at a game end ({@link WorkerStop},
 * {@code contracts/cli.md} § Match worker stop protocol); otherwise, and past the
 * supervisor's timeout, its process tree is killed.
 */
public class MatchWorkerMain {

    static final int DEFAULT_BEST_OF = 7;
    static final int DEFAULT_SIDE_B_WEIGHT = 4;
    /** A progress line every this many matches. */
    static final int PROGRESS_EVERY = 10;

    static final String OUTPUT_FILE = "output.file";
    static final String EFFECT_RECORDS_DIR = "effect.records.dir";
    static final String RUN_ID = "match.run.id";
    static final String BEST_OF = "match.best.of";
    static final String SIDE_A_DECKS_FILE = "side.a.decks.file";
    static final String SIDE_B_DECKS_FILE = "side.b.decks.file";
    static final String SIDE_B_DECKS_WEIGHT = "side.b.decks.weight";
    static final String DECKS_ONLY = "sealed.decks.only";
    static final String EFFECT_WORKER_INDEX = "effect.worker.index";
    /** Set by the supervisor under {@code --allow-degraded}: records are written on a short engine. */
    static final String ALLOW_DEGRADED = "worker.allow.degraded";
    static final String PROGRESS_FILE = "sealed.progress.file";
    static final String EFFECT_ALTERED_CARD_SCRIPTS = "effect.altered.card.scripts";

    /**
     * Validated worker configuration parsed from the JVM system properties.
     * A pure value object — no Forge or filesystem touching here so the parse
     * step can be exercised independently of the rest of the worker.
     */
    record WorkerConfig(
            Optional<Path> outputFile,
            String runId,
            int bestOf,
            Optional<Path> sideADecksFile,
            Optional<Path> sideBDecksFile,
            int sideBWeight,
            Optional<Path> effectRecordsDir,
            int workerIndex,
            String workerLifetime,
            boolean decksOnly,
            Optional<Path> progressFile,
            WorkerStop stop,
            CollectionCaps caps) {

        /**
         * Records-only: no sealed corpus is written at all.
         *
         * <p>The coverage and altered-card collectors reuse this worker, and they
         * must never touch {@code match-outcomes.txt} or {@code cards-played.txt}
         * — their decks are built for coverage, not for a fair self-play sample,
         * and mixing them into the sealed corpus would corrupt the scorer's
         * training data. The guard lives here rather than in the Python
         * supervisor because it is this class that constructs the writers.
         */
        boolean recordsOnly() {
            return outputFile.isEmpty();
        }

        boolean collectsEffectRecords() {
            return effectRecordsDir.isPresent();
        }
    }

    public static void main(String[] args) {
        ToolMain.guard(() -> work(args));
    }

    /** The worker itself; an exit it requests ends the process through {@link ToolMain#guard}. */
    static void work(String[] args) {
        // The recycle time counts from here, before Forge is initialised.
        long started = System.nanoTime();
        WorkerConfig config = parseConfig(started);
        initializeForge(config);
        runForever(config);
    }

    /**
     * Read every JVM system property the worker depends on, validate it, and
     * package the result as a {@link WorkerConfig}. Exits the process with
     * {@link ExitCode#BAD_CONFIG} on any malformed input.
     */
    static WorkerConfig parseConfig() {
        return parseConfig(System.nanoTime());
    }

    /**
     * {@link #parseConfig()}, the stop's recycle time counted from
     * {@code startedNanos}.
     */
    static WorkerConfig parseConfig(long startedNanos) {
        Optional<Path> outputFile = WorkerProperties.optionalPath(OUTPUT_FILE);
        Optional<Path> effectRecordsDir = WorkerProperties.optionalPath(EFFECT_RECORDS_DIR);
        requireAnOutput(outputFile, effectRecordsDir);

        String runId = WorkerProperties.require(RUN_ID);

        int bestOf = NumericProperties.bestOf(
                NumericProperties.IntSetting.bestOf(BEST_OF, DEFAULT_BEST_OF));

        Optional<Path> sideADecks = WorkerProperties.optionalPath(SIDE_A_DECKS_FILE);
        Optional<Path> sideBDecks = WorkerProperties.optionalPath(SIDE_B_DECKS_FILE);

        requireWeightOnlyWithSideBDecks(sideBDecks);

        int sideBWeight = NumericProperties.intProperty(
                new NumericProperties.IntSetting(SIDE_B_DECKS_WEIGHT, DEFAULT_SIDE_B_WEIGHT,
                        NumericProperties.IntConstraint.atLeast(1)),
                WorkerProperties.OnMalformed.EXIT);

        // A coverage or altered-card deck belongs to no set, so the roll's
        // Forge-method branch would resolve its sentinel set code against
        // Forge's booster/edition tables and throw. This forces the roll to
        // the decks file every time. See MatchGenerator.rollIsFileSample().
        boolean decksOnly = WorkerProperties.flag(DECKS_ONLY);
        requireBothDecksFilesWhenDecksOnly(decksOnly, sideADecks, sideBDecks);

        int workerIndex = NumericProperties.intProperty(
                new NumericProperties.IntSetting(EFFECT_WORKER_INDEX, 0,
                        NumericProperties.IntConstraint.atLeast(0)),
                WorkerProperties.OnMalformed.EXIT);

        // The supervisor recycles the longest-running worker every status interval
        // and restarts anything that crashes, so one run is hundreds of JVM
        // lifetimes per worker slot. Every counter the shard writer keeps restarts
        // at zero with the JVM, so the shard token has to name the lifetime as well
        // as the slot; without it a run's record and game ids repeat once per
        // restart and unrelated games merge under one game_id. Minted here rather
        // than taken from the launcher so no spawn site can omit or repeat it.
        String workerLifetime = RecordShardWriter.mintLifetime();

        // A counter, not a corpus: read independent of every other property
        // here, and never validated against output.file / effect.records.dir,
        // because a progress tally must be obtainable even in records-only
        // mode -- that independence is the whole point (see the class-level
        // Javadoc entry for this property).
        Optional<Path> progressFile = WorkerProperties.optionalPath(PROGRESS_FILE);

        // Read with the rest, before Forge is initialised, so a malformed
        // value exits at once.
        WorkerStop stop = WorkerStop.fromSystemProperties(startedNanos);
        // The caps too: a listed rule's own directed-fork probability is the
        // one cap whose malformed value is refused (CollectionCaps).
        CollectionCaps caps = CollectionCaps.fromSystemProperties();

        return new WorkerConfig(
                outputFile, runId, bestOf, sideADecks, sideBDecks, sideBWeight,
                effectRecordsDir, workerIndex, workerLifetime, decksOnly, progressFile, stop,
                caps);
    }

    private static void requireAnOutput(Optional<Path> outputFile, Optional<Path> effectRecordsDir) {
        if (outputFile.isEmpty() && effectRecordsDir.isEmpty()) {
            throw ToolMain.badConfig(
                    "-D" + OUTPUT_FILE + " is required unless -D" + EFFECT_RECORDS_DIR
                            + " is set (records-only mode)");
        }
    }

    private static void requireWeightOnlyWithSideBDecks(Optional<Path> sideBDecks) {
        if (sideBDecks.isEmpty() && WorkerProperties.optional(SIDE_B_DECKS_WEIGHT).isPresent()) {
            throw ToolMain.badConfig(
                    "-D" + SIDE_B_DECKS_WEIGHT + " is only valid with -D" + SIDE_B_DECKS_FILE);
        }
    }

    private static void requireBothDecksFilesWhenDecksOnly(
            boolean decksOnly, Optional<Path> sideADecks, Optional<Path> sideBDecks) {
        boolean bothGiven = sideADecks.isPresent() && sideBDecks.isPresent();
        if (decksOnly && !bothGiven) {
            throw ToolMain.badConfig("-D" + DECKS_ONLY + " requires both -D"
                    + SIDE_A_DECKS_FILE + " and -D" + SIDE_B_DECKS_FILE);
        }
    }

    private static void initializeForge(WorkerConfig config) {
        // Stage four's altered-card scripts are already in Forge's custom-cards
        // directory: AlteredCardSidecarMain put them there, in one process, before
        // the first worker started. This one registers their names and does
        // not copy. A dozen workers each copying thousands of scripts into
        // that one shared directory while the others walk it during
        // FModel.initialize is a race, and a worker that reads it half-written
        // has a card database missing the very altered cards its decks name.
        ForgeEnvironmentInitializer.initializeWorker(System.out,
                WorkerProperties.optionalPath(EFFECT_ALTERED_CARD_SCRIPTS).orElse(null),
                "Starting match generation.");
        System.out.println("Match format: best-of-" + config.bestOf());
    }

    private static void runForever(WorkerConfig config) {
        List<String> sealedLegalSets = BoosterTemplates.sealedLegalSets();
        System.out.println("Sealed-legal sets: " + sealedLegalSets.size());

        MatchGenerator.DeckSource sideA = loadDecks(config.sideADecksFile(), "side-A");
        MatchGenerator.DeckSource sideB = loadDecks(config.sideBDecksFile(), "side-B");

        // In records-only mode the sealed corpus is not constructed at all —
        // not constructed-and-unused, so there is no path by which a coverage
        // or altered-card run can append to it.
        Optional<SealedCorpus> sealedCorpus = config.outputFile().map(SealedCorpus::beside);
        // Never gated by recordsOnly(): a progress tally is not a corpus, and
        // gating it on the same guard that keeps records-only mode out of the
        // sealed corpus would leave a records-only round's progress file never
        // growing.
        Optional<ProgressWriter> progress = config.progressFile().map(ProgressWriter::new);

        CollectionCaps caps = config.caps();
        RecordShardWriter effectRecords = openEffectRecords(config, caps);

        // Forge is initialised by now, so the preferences read back are the
        // engine's own; printed before the first match, whatever its counts.
        WorkerStatus status = WorkerStatus.ofThisJvm(config.workerLifetime());
        status.atStartup();
        requireWholeEngine(config.collectsEffectRecords(), WorkerProperties.flag(ALLOW_DEGRADED), status);
        // A stop file already there, or a recycle time already past, stops
        // the worker before its first match, once Forge is initialised.
        WorkerStop stop = config.stop();
        stop.describe().ifPresent(System.out::println);
        GamePlayer gamePlayer = new GamePlayer(new GamePlayer.Config(
                config.bestOf(), effectRecords, caps, stop, forge.game.Match::startGame));
        MatchGenerator generator = MatchGenerator.builder(sealedLegalSets, config.runId())
                .gamePlayer(gamePlayer)
                .sideA(sideA)
                .sideB(sideB, config.sideBWeight())
                .excludedCards(HoldoutCards.fromSystemProperty())
                .decksOnly(config.decksOnly())
                .build();

        WorkerLoop.Progress matches = new WorkerLoop.Progress(
                System.out, PROGRESS_EVERY, "matches generated", "Error generating match");
        WorkerLoop.Ending ending;
        try {
            ending = WorkerLoop.runUntilBroken(
                    () -> oneMatch(generator::generateMatch, sealedCorpus, progress, status),
                    matches, stop);
        } finally {
            // Whatever ended the loop, the counts so far are printed: a
            // worker giving up or stopping is when they matter most.
            status.afterMatch();
        }
        throw stopGracefully(ending, matches, gamePlayer.gamesPlayed(), effectRecords);
    }

    /**
     * One match: played, recorded, and the status line printed when its
     * counts changed, however the match ended, one that threw included.
     */
    static WorkerLoop.Outcome oneMatch(
            java.util.function.Supplier<MatchGenerationResult> match,
            Optional<SealedCorpus> sealedCorpus, Optional<ProgressWriter> progress,
            WorkerStatus status) {
        try {
            recordMatch(match.get(), sealedCorpus, progress);
        } finally {
            status.afterMatch();
        }
        return WorkerLoop.Outcome.COMPLETED;
    }

    /**
     * End a worker the stop asked to end: its last game is over and its
     * marker written, so the shard is closed whole, the acknowledgement
     * printed, and the process exits {@link ExitCode#OK}.
     */
    static ToolMain.Exit stopGracefully(
            WorkerLoop.Ending ending, WorkerLoop.Progress progress, long games,
            RecordShardWriter effectRecords) {
        if (effectRecords != null) {
            effectRecords.close();
        }
        progress.stream().println(WorkerLoop.stoppedLine(ending, progress, games));
        progress.stream().flush();
        return ToolMain.exit(ExitCode.OK);
    }

    /**
     * Name the directed-fork state at startup, as the probe state is, and any
     * rule the worker cannot fork for. The supervisor's startup check refuses
     * such a rule before a worker starts (FR-014), so one here means the
     * worker was started some other way; it takes no fork for it.
     */
    private static void announceDirectedForks(CollectionCaps caps) {
        System.out.println("Directed forks: " + String.join(",", caps.directedForkRules())
                + ", up to " + caps.directedForksPerGame() + " per game, probability "
                + caps.directedForkProbability() + ownProbabilities(caps));
        for (String rule : caps.directedForkRules()) {
            if (DirectedRules.registered().find(rule).isEmpty()) {
                System.err.println("Directed forks: " + rule
                        + " is not registered in forge-connector; it takes no fork");
            }
        }
    }

    /**
     * Refuse to go on, before a game is played or a record written, when a
     * run collecting effect records meets an engine short of its hooks: the
     * supervisor stops such a run only at its next scan, and every game the
     * workers finish meanwhile would land in the shard under a mode that
     * claims more than the engine attributed.
     *
     * @throws ToolMain.Exit with {@link ExitCode#BAD_CONFIG}, the shortfall named
     */
    static void requireWholeEngine(boolean collectsRecords, boolean allowDegraded, WorkerStatus status) {
        if (!collectsRecords || allowDegraded) {
            return;
        }
        List<String> shortfall = status.shortfall();
        if (!shortfall.isEmpty()) {
            throw ToolMain.badConfig("the engine lacks what the effect-record hooks need: "
                    + String.join("; ", shortfall)
                    + " (the collector's --allow-degraded collects anyway)");
        }
    }

    /** The rules' own probabilities, by rule id in name order, or nothing when none has one. */
    private static String ownProbabilities(CollectionCaps caps) {
        return caps.directedRuleProbabilities().isEmpty() ? ""
                : ", by rule " + new TreeMap<>(caps.directedRuleProbabilities());
    }

    /**
     * The shard this worker appends effect records to, announced on stdout
     * with the collection state it runs under, or null when the run collects
     * none.
     */
    static RecordShardWriter openEffectRecords(WorkerConfig config, CollectionCaps caps) {
        if (!config.collectsEffectRecords()) {
            return null;
        }
        RecordShardWriter effectRecords = new RecordShardWriter(
                config.effectRecordsDir().orElseThrow(),
                new ShardId(config.runId(), config.workerIndex(), config.workerLifetime()),
                caps.maxRecordsPerGame());
        System.out.println(
                "Effect records: " + effectRecords.path()
                        + " [mode=" + AttributionMode.detect().wireName() + "]");
        // The mode is one hook's answer, so a partly-applied patch still
        // reads "patched" while a channel this run meant to collect is
        // quietly empty. This is what names that, for a reader of the log;
        // the supervisor reads both from the status line (WorkerStatus).
        System.out.println(PatchHooks.report());
        if (caps.randomPlayerEnabled()) {
            // Named at startup the way the probe state is: a run whose
            // random-player matches wrote no sealed rows is a run someone
            // asked for, and the log is where that is checked.
            System.out.println("Random player: share=" + caps.randomPlayerShare()
                    + ", probability=" + caps.randomPlayerProbability()
                    + " (random-player matches write effect records only)");
        }
        caps.aimedAt().ifPresent(rules -> System.out.println(
                "Aimed at: " + (rules.isEmpty() ? "no rule" : String.join(",", rules))
                        + " (every record carries aimed_at; a game a steered deck"
                        + " plays carries its two decks' rules instead)"));
        if (caps.directedForksEnabled()) {
            announceDirectedForks(caps);
        }
        if (caps.countDroppedEvents()) {
            System.out.println("Dropped events: counted per game into "
                    + GameRecording.droppedEventsFile(effectRecords));
        }
        // A graceful stop closes the shard itself (stopGracefully), and every
        // game end writes the block in flight (RecordShardWriter.endGame).
        // This hook covers the JVM's other orderly exits: a worker giving up,
        // an Error that ends it, a console Ctrl-C reaching a worker started
        // outside the stop protocol. It writes the cut game's records so
        // far, which carry no marker. A kill (taskkill /F) runs no hook and
        // loses the game in progress only.
        Runtime.getRuntime().addShutdownHook(new Thread(effectRecords::close));
        return effectRecords;
    }

    /**
     * Record one completed match to the sealed corpus and the progress file,
     * each when the worker has one. Factored out of {@link #runForever}'s
     * infinite loop so the independence this method's contract depends on —
     * the progress line is written whether or not there is a sealed corpus —
     * is exercisable by a plain unit test that constructs a
     * {@link MatchGenerationResult} fixture and never touches Forge.
     */
    static void recordMatch(
            MatchGenerationResult result,
            Optional<SealedCorpus> sealedCorpus,
            Optional<ProgressWriter> progress) {
        // Records-only per match (024 FR-025), beside the per-worker mode an
        // absent corpus expresses: a random-player match had one player playing
        // at random, so its outcome says nothing about either deck and
        // neither sealed file may take a row from it. Its effect records
        // were written as the games ran; only the progress line is left.
        if (!result.randomPlayer()) {
            sealedCorpus.ifPresent(corpus -> corpus.record(result));
        }
        // Unconditional on the corpus: a records-only round (none) must still
        // advance its progress file, or a bounded round built on this worker
        // can never observe that it is done.
        progress.ifPresent(ProgressWriter::write);
    }

    /** Forge-built decks when no file is named; exits with {@link ExitCode#BAD_CONFIG} on a file that does not load. */
    private static MatchGenerator.DeckSource loadDecks(Optional<Path> file, String label) {
        if (file.isEmpty()) {
            return MatchGenerator.DeckSource.FORGE_BUILT;
        }
        Path path = file.get();
        System.out.println("Loading " + label + " decks from " + path);
        try {
            GeneratedDecksIndex index = GeneratedDecksIndex.load(path);
            System.out.println("Loaded " + index.size() + " " + label + " decks.");
            return new MatchGenerator.DeckSource.FileSampled(index);
        } catch (Exception e) {
            throw ToolMain.badConfig(
                    "loading " + label + " decks file: " + e.getMessage());
        }
    }
}
