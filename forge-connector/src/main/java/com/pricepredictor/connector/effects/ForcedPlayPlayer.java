package com.pricepredictor.connector.effects;

/**
 * A player controller that consults a directed fork's forced play before its
 * own choices (FR-010b): the random player, whose fork copy keeps playing at
 * random everywhere the play does not decide. A plain Forge AI player is replaced by a
 * {@link ForcingPlayerController} instead.
 */
public interface ForcedPlayPlayer {

    /** Consult {@code run} first at every decision it may make. */
    void force(ForcedPlayRun run);
}
