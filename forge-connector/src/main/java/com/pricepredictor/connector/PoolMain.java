package com.pricepredictor.connector;

import forge.util.MyRandom;

import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;

/**
 * CLI entry point for sealed pool generation.
 *
 * <p>Usage:
 * <pre>
 *   java -cp &lt;classpath&gt; com.pricepredictor.connector.PoolMain
 *       [--set &lt;SET_CODE&gt; | --one-random-set]
 *       --size &lt;N&gt;
 *       --pools-path &lt;PATH&gt;
 *       [--exclude-cards &lt;FILE&gt;]
 * </pre>
 *
 * <p>When {@code --set} is omitted, each pool is generated from a randomly
 * selected sealed-legal set (per-pool randomness); under
 * {@code --one-random-set}, one sealed-legal set is drawn and every pool is
 * opened from it.
 *
 * <p>Writes {@code pools.txt} to the specified path — one pool per line,
 * formatted as {@code SET_CODE;Card1|Card2|...|CardN}. Streams a progress
 * line to stdout every {@link #PROGRESS_EVERY} pools. Exits per
 * {@link ToolMain#run}.
 */
public class PoolMain {

    private static final ToolMain.Flag SET = new ToolMain.Flag("--set");
    private static final ToolMain.Flag SIZE = new ToolMain.Flag("--size");
    private static final ToolMain.Flag POOLS_PATH = new ToolMain.Flag("--pools-path");
    private static final ToolMain.Flag EXCLUDE_CARDS = new ToolMain.Flag("--exclude-cards");
    private static final ToolMain.Flag ONE_RANDOM_SET = new ToolMain.Flag("--one-random-set");

    /**
     * Pools generated per call when every pool is from one set: large enough
     * to amortise the generator's per-call set lookup, small enough that the
     * progress lines keep coming.
     */
    static final int SINGLE_SET_BATCH = 1000;

    /** A progress line every this many pools written. */
    static final int PROGRESS_EVERY = 1000;

    public static void main(String[] args) {
        ToolMain.run(() -> work(args));
    }

    /** The generation itself; an exit it requests ends the process through {@link ToolMain#run}. */
    static void work(String[] args) throws java.io.IOException {
        ToolMain.Args cli = ToolMain.args(
                args, Set.of(ONE_RANDOM_SET), SET, SIZE, POOLS_PATH, EXCLUDE_CARDS);
        String setCode = cli.get(SET);
        boolean oneRandomSet = cli.has(ONE_RANDOM_SET);
        if (setCode != null && oneRandomSet) {
            throw ToolMain.badConfig("--set names the set --one-random-set would draw; pass one of them");
        }
        String poolsPath = cli.require(POOLS_PATH);
        String excludePath = cli.get(EXCLUDE_CARDS);
        int poolCount = cli.intValue(SIZE, 10000);
        ForgeEnvironmentInitializer.initialize();
        writePools(new PoolRequest(
                setCode, oneRandomSet, poolCount, Path.of(poolsPath), excludePath));
    }

    /**
     * What one pool generation writes.
     *
     * @param requestedSet the set every pool is opened from, as given — an
     *                     alias is written under its edition's own code — or
     *                     null for a random set
     * @param oneRandomSet with no {@code requestedSet}, draw one set for
     *                     every pool rather than one per pool
     * @param outputDir    the directory {@code pools.txt} is written to
     * @param excludePath  the file listing the cards no booster may hold, or null
     */
    record PoolRequest(
            String requestedSet, boolean oneRandomSet, int poolCount, Path outputDir,
            String excludePath) {}

    /** Write {@code poolCount} pools to {@code pools.txt} under {@code outputDir}. */
    static void writePools(PoolRequest request) throws java.io.IOException {
        String setCode = BoosterTemplates.canonicalCode(request.requestedSet());
        if (setCode == null && request.oneRandomSet()) {
            setCode = SetChooser.of(null, MyRandom.getRandom()).next();
        }
        HoldoutCards excluded = excludedCards(request.excludePath());

        PoolGenerator generator = new PoolGenerator();
        Files.createDirectories(request.outputDir());
        Path outputFile = request.outputDir().resolve("pools.txt");

        SetChooser sets = SetChooser.of(setCode, MyRandom.getRandom());
        int poolCount = request.poolCount();
        if (sets.isRandom()) {
            System.out.println("Generating " + poolCount
                    + " sealed pools from random sets ("
                    + sets.sealedLegalCount() + " sealed-legal)...");
        } else {
            System.out.println("Generating " + poolCount + " " + setCode + " sealed pools...");
        }

        try (BufferedWriter writer = Files.newBufferedWriter(outputFile)) {
            new PoolLines(generator, sets, excluded, writer).write(poolCount);
        }

        System.out.println("Done: " + poolCount + " pools written to " + outputFile);
    }

    /**
     * The cards a depleted run keeps out of every booster, so no training
     * game holds one and none has to be discarded later; none without a list.
     */
    private static HoldoutCards excludedCards(String excludePath) throws java.io.IOException {
        if (excludePath == null) {
            return HoldoutCards.NONE;
        }
        HoldoutCards excluded = HoldoutCards.load(Path.of(excludePath));
        System.out.println("Depleting pools of " + excluded.size() + " cards from "
                + excludePath);
        return excluded;
    }

    /** Pools generated and written one line each, with a progress line every {@link #PROGRESS_EVERY}. */
    private record PoolLines(
            PoolGenerator generator, SetChooser sets, HoldoutCards excluded, BufferedWriter writer) {

        void write(int poolCount) throws java.io.IOException {
            int written = 0;
            while (written < poolCount) {
                // A random set is drawn per pool, so those pools come one at a time.
                int batch = sets.isRandom() ? 1 : Math.min(SINGLE_SET_BATCH, poolCount - written);
                written += writeBatch(sets.next(), batch);

                if (written % PROGRESS_EVERY == 0) {
                    System.out.println("Generated " + written + "/" + poolCount + " pools");
                    System.out.flush();
                }
            }
        }

        /** {@code batch} pools of {@code setCode}, written; returns how many. */
        private int writeBatch(String setCode, int batch) throws java.io.IOException {
            List<List<String>> pools = generator.generate(setCode, batch, excluded);
            for (List<String> pool : pools) {
                writer.write(setCode);
                writer.write(CardNameList.FIELD_SEPARATOR);
                writer.write(CardNameList.format(pool));
                writer.newLine();
            }
            return pools.size();
        }
    }
}
