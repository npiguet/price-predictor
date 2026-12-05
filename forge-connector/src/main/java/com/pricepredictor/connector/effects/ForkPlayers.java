package com.pricepredictor.connector.effects;

import forge.game.Game;

import java.util.Random;

/**
 * Makes a fork's players play as the live game's do (D4).
 *
 * <p>A game copy builds each player's controller afresh from its lobby player,
 * and a player that needs attaching to its game before it plays as itself, the
 * random player, would otherwise play the fork as the plain AI. The match
 * runner knows which players those are; the recording only knows when a fork
 * starts playing on.
 */
@FunctionalInterface
public interface ForkPlayers {

    /** No player needs attaching: both are the plain AI. */
    ForkPlayers NONE = (fork, candidates, fruitless, random) -> { };

    /**
     * Attach the fork's players to {@code fork}.
     *
     * @param candidates the fork's own priority stops, which a random player
     *                   draws its plays from
     * @param fruitless  the fork's own free activations that changed nothing
     * @param random     the player's draws, seeded from the game's fork seed
     *                   rather than the match's source, so a fork leaves
     *                   later games' players as they would have been
     */
    void attach(Game fork, PriorityCandidates candidates, FruitlessActivations fruitless, Random random);
}
