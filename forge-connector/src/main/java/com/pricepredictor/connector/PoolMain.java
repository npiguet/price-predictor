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
        writePools(setCode, oneRandomSet, poolCount, Path.of(poolsPath), excludePath);
    }

    /**
     * Write {@code poolCount} pools to {@code pools.txt} under {@code outputDir}.
     *
     * @param requestedSet the set every pool is opened from, as given — an
     *                     alias is written under its edition's own code — or
     *                     null for a random set
     * @param oneRandomSet with no {@code requestedSet}, draw one set for
     *                     every pool rather than one per pool
     */
    static void writePools(
            String requestedSet, boolean oneRandomSet, int poolCount, Path outputDir,
            String excludePath)
            throws java.io.IOException {
        String setCode = BoosterTemplates.canonicalCode(requestedSet);
        if (setCode == null && oneRandomSet) {
            setCode = SetChooser.of(null, MyRandom.getRandom()).next();
        }
        // A depleted run: the named cards never enter a booster, so no
        // training game holds one and none has to be discarded later.
        HoldoutCards excluded = HoldoutCards.NONE;
        if (excludePath != null) {
            excluded = HoldoutCards.load(Path.of(excludePath));
            System.out.println("Depleting pools of " + excluded.size() + " cards from "
                    + excludePath);
        }

        PoolGenerator generator = new PoolGenerator();
        Files.createDirectories(outputDir);
        Path outputFile = outputDir.resolve("pools.txt");

        SetChooser sets = SetChooser.of(setCode, MyRandom.getRandom());
        if (sets.isRandom()) {
            System.out.println("Generating " + poolCount
                    + " sealed pools from random sets ("
                    + sets.sealedLegalCount() + " sealed-legal)...");
        } else {
            System.out.println("Generating " + poolCount + " " + setCode + " sealed pools...");
        }

        try (BufferedWriter writer = Files.newBufferedWriter(outputFile)) {
            int written = 0;
            while (written < poolCount) {
                // A random set is drawn per pool, so those pools come one at a time.
                int batch = sets.isRandom() ? 1 : Math.min(SINGLE_SET_BATCH, poolCount - written);
                String poolSetCode = sets.next();

                List<List<String>> pools = generator.generate(poolSetCode, batch, excluded);
                for (List<String> pool : pools) {
                    writer.write(poolSetCode);
                    writer.write(CardNameList.FIELD_SEPARATOR);
                    writer.write(CardNameList.format(pool));
                    writer.newLine();
                    written++;
                }

                if (written % PROGRESS_EVERY == 0) {
                    System.out.println("Generated " + written + "/" + poolCount + " pools");
                    System.out.flush();
                }
            }
        }

        System.out.println("Done: " + poolCount + " pools written to " + outputFile);
    }
}
