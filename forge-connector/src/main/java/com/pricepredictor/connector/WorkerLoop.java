package com.pricepredictor.connector;

import java.io.PrintStream;

/**
 * The loop every autonomous worker runs — {@link MatchWorkerMain},
 * {@link DraftWorkerMain}, {@link DraftGameWorkerMain}: attempt one unit of
 * work, repeat until the supervisor kills the process, or until too many
 * attempts in a row produce nothing.
 *
 * <p>The cap is what keeps a broken configuration from spinning forever. The
 * supervisors bound a run by watching output grow, so a worker whose every
 * attempt throws — or quietly returns nothing — leaves that output flat, and
 * the run never ends with nothing to show for it. That is not hypothetical:
 * a sentinel set code once made every match attempt throw, and a draft
 * worker given a set with no booster template skipped every draft in silence.
 */
final class WorkerLoop {

    /**
     * How many attempts may fail in a row, with no success between them,
     * before the worker gives up.
     *
     * <p>Ten. A worker whose every attempt fails does so in milliseconds, so
     * ten attempts cost well under a second and the supervisor restarts the
     * slot at once; a worker whose attempts mostly succeed never reaches ten,
     * because any success resets the count — a run of ten failures with not
     * one success between them is not bad luck, it is a broken configuration.
     */
    static final int MAX_CONSECUTIVE_FAILURES = 10;

    /** What one attempt came to. */
    enum Outcome {
        /** It produced its unit of work; the failure count resets. */
        COMPLETED,
        /**
         * It produced nothing, for a reason it has already logged and that the
         * next attempt will likely meet again: counts as a failure.
         */
        SKIPPED,
        /**
         * It produced nothing because the supervisor said so (an aborted draft):
         * not the worker's failure and not a success, so the count stands.
         */
        ABANDONED
    }

    /** One attempt. An exception counts as a failure, and its stack trace is logged. */
    @FunctionalInterface
    interface Attempt {
        Outcome run() throws Exception;
    }

    /**
     * How a worker names its progress.
     *
     * @param stream     where the progress line goes; stderr for a worker whose
     *                   stdout is a protocol channel
     * @param every      a line every this many completed attempts
     * @param completed  the progress noun, e.g. {@code "matches generated"}
     * @param failure    the error prefix, e.g. {@code "Error generating match"}
     */
    record Progress(PrintStream stream, int every, String completed, String failure) {}

    private WorkerLoop() {
    }

    /**
     * Run attempts until {@code maxConsecutiveFailures} fail in a row.
     *
     * <p>Errors (OOM and friends) are not caught: they propagate untouched and
     * the supervisor restarts the worker.
     *
     * @return how many attempts completed before the cap was reached. On a
     *         healthy worker this never returns — the supervisor kills it.
     */
    static long run(Attempt attempt, int maxConsecutiveFailures, Progress progress) {
        return run(attempt, maxConsecutiveFailures, progress, WorkerStop.NEVER).completed();
    }

    /**
     * How a run of attempts ended.
     *
     * @param completed the attempts that completed
     * @param stopped   why the worker stopped gracefully, or null when it gave up
     */
    record Ending(long completed, String stopped) {
    }

    /**
     * Run attempts until {@code maxConsecutiveFailures} fail in a row, or
     * until {@code stop} asks the worker to stop: before an attempt, or at a
     * game end inside one ({@link WorkerStop.Requested}), which is neither a
     * success nor a failure.
     */
    static Ending run(
            Attempt attempt, int maxConsecutiveFailures, Progress progress, WorkerStop stop) {
        Tally tally = new Tally(maxConsecutiveFailures, progress);
        while (true) {
            var before = stop.reason();
            if (before.isPresent()) {
                return new Ending(tally.completed, before.get());
            }
            Outcome outcome;
            try {
                outcome = attempt.run();
            } catch (WorkerStop.Requested requested) {
                return new Ending(tally.completed, requested.reason());
            } catch (Exception e) {
                outcome = failed(e, progress);
            }
            if (tally.gaveUpAfter(outcome)) {
                return new Ending(tally.completed, null);
            }
        }
    }

    /** An attempt that threw, its stack trace logged: a failure. */
    private static Outcome failed(Exception e, Progress progress) {
        System.err.println(progress.failure() + ": " + e.getMessage());
        e.printStackTrace(System.err);
        return Outcome.SKIPPED;
    }

    /** The attempts a run has completed, and the failures since its last success. */
    private static final class Tally {

        private final int maxConsecutiveFailures;
        private final Progress progress;
        private long completed;
        private int consecutiveFailures;

        Tally(int maxConsecutiveFailures, Progress progress) {
            this.maxConsecutiveFailures = maxConsecutiveFailures;
            this.progress = progress;
        }

        /** Count {@code outcome}; whether it makes the failures in a row reach the cap. */
        boolean gaveUpAfter(Outcome outcome) {
            switch (outcome) {
                case COMPLETED -> complete();
                case SKIPPED -> {
                    consecutiveFailures++;
                    return consecutiveFailures >= maxConsecutiveFailures;
                }
                case ABANDONED -> {
                    // Neither: the supervisor decided, and it is counting.
                }
            }
            return false;
        }

        private void complete() {
            completed++;
            consecutiveFailures = 0;
            if (completed % progress.every() == 0) {
                progress.stream().println("Worker: " + completed + " " + progress.completed());
                progress.stream().flush();
            }
        }
    }

    /**
     * Run attempts until the cap, then say why and exit
     * {@link ExitCode#FAILURE}, so the supervisor
     * restarts the slot and the operator sees a failing worker rather than a
     * run that never finishes.
     */
    static void runUntilBroken(Attempt attempt, Progress progress) {
        runUntilBroken(attempt, progress, WorkerStop.NEVER);
    }

    /**
     * The same, returning instead when {@code stop} asks the worker to stop
     * gracefully: the caller closes what it writes, prints
     * {@link #stoppedLine} and exits {@link ExitCode#OK}.
     *
     * @return the ending of a graceful stop; a worker that gives up never returns
     */
    static Ending runUntilBroken(Attempt attempt, Progress progress, WorkerStop stop) {
        Ending ending = run(attempt, MAX_CONSECUTIVE_FAILURES, progress, stop);
        if (ending.stopped() != null) {
            return ending;
        }
        System.err.println("Worker giving up after " + MAX_CONSECUTIVE_FAILURES
                + " consecutive failed attempts with no success between them ("
                + ending.completed() + " " + progress.completed() + " in this JVM). Exiting "
                + "non-zero so the supervisor restarts the slot and the operator sees "
                + "a failing worker rather than a run that never finishes.");
        System.err.flush();
        throw ToolMain.exit(ExitCode.FAILURE);
    }

    /** The first words of {@link #stoppedLine}: a graceful stop, which is no failure. */
    static final String STOPPED = "Worker: stopped at a game end";

    /** What follows the progress noun in {@link #stoppedLine}, before the games. */
    static final String IN_THIS_JVM = " in this JVM; ";
    /** The rest of {@link #stoppedLine}, after the games. */
    static final String GAMES_TAIL = " games played; output closed, exiting 0";

    /**
     * The line a worker prints once it has stopped gracefully and closed
     * what it writes, just before it exits {@link ExitCode#OK}: why, the
     * attempts (matches) it completed, and the games it played to their
     * end, a match it left unfinished included.
     */
    static String stoppedLine(Ending ending, Progress progress, long games) {
        return STOPPED + " (" + ending.stopped() + "); " + ending.completed() + " "
                + progress.completed() + IN_THIS_JVM + games + GAMES_TAIL;
    }
}
