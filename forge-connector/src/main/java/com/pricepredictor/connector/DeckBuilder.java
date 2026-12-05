package com.pricepredictor.connector;

import forge.deck.Deck;
import forge.gamemodes.limited.BoosterDeckBuilder;
import forge.gamemodes.limited.DeckColors;
import forge.gamemodes.limited.DraftedColorCommitment;
import forge.gamemodes.limited.SealedDeckBuilder;
import forge.item.PaperCard;
import forge.util.MyRandom;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Builds a 40-card sealed deck from a sealed pool using one of the four
 * weighted {@link BuildMethod}s.
 *
 * <p>"Nonland card" means a card that is not a land (creature, instant, sorcery, enchantment, artifact,
 * planeswalker) — cards whose type line does not include "Land". Non-basic lands (dual
 * lands, utility lands) are treated as lands throughout.
 *
 * <p>{@link ForgeEnvironmentInitializer#initialize()} must have been called before use.
 */
public class DeckBuilder {

    static final int DECK_SIZE = 40;

    /** Nonland cards {@link BuildMethod#RANDOM} draws: a typical 23-nonland-card, 17-land deck. */
    static final int RANDOM_DECK_NONLANDS = 23;

    private final Random random;

    /** A constructed deck together with the method that produced it. */
    public record BuiltDeck(Deck deck, BuildMethod method) {}

    public DeckBuilder() {
        this.random = MyRandom.getRandom();
    }

    DeckBuilder(Random random) {
        this.random = random;
    }

    /**
     * Build a deck from the given pool using a randomly selected weighted method,
     * returning the deck alongside the deck label so callers can record which
     * strategy was used.
     *
     * @param pool sealed pool cards (no basic lands)
     * @return the 40-card deck and its build method
     */
    public BuiltDeck buildDeck(List<PaperCard> pool) {
        BuildMethod method = selectMethod();
        Deck deck = switch (method) {
            case FORGE_BEST -> buildStandard(pool);
            case FORGE_3SUB, FORGE_8SUB -> buildWithSwaps(pool, method.swaps());
            case RANDOM -> buildRandom(pool);
        };
        return new BuiltDeck(deck, method);
    }

    BuildMethod selectMethod() {
        return BuildMethod.forRoll(random.nextDouble());
    }

    Deck buildStandard(List<PaperCard> pool) {
        return new SealedDeckBuilder(new ArrayList<>(pool)).buildDeck();
    }

    /**
     * Build a deck from a <em>drafted</em> pool the way Forge itself does.
     *
     * <p>Not interchangeable with {@link #buildStandard}. Both end up in the same
     * {@code LimitedDeckBuilder}, but they differ in where the colour pair comes from, and a
     * drafted pool is the case where that matters. {@code SealedDeckBuilder} re-derives colours
     * from the top third of the ranked pool, which is right for a sealed pool nobody has made
     * decisions about. A drafted pool was assembled by a drafter that committed to two colours
     * early and let that commitment steer every later pick, so the pool only makes sense read
     * against those colours — Forge passes them to {@link BoosterDeckBuilder} for exactly that
     * reason ({@code LimitedPlayerAI.buildDeck}). Re-deriving them can land on a pair the pool
     * was never drafted for, leaving too few on-colour playables and a deck padded out with
     * basic lands.
     *
     * @param picksInPickOrder the drafter's draft picks, earliest pick first — the order is
     *                         load-bearing, since the colour commitment is replayed from it
     * @return the 40-card deck
     */
    Deck buildDrafted(List<PaperCard> picksInPickOrder) {
        DeckColors colors = DraftedColorCommitment.replay(picksInPickOrder);
        return new BoosterDeckBuilder(new ArrayList<>(picksInPickOrder), colors).buildDeck();
    }

    Deck buildWithSwaps(List<PaperCard> pool, int swapCount) {
        List<PaperCard> standard = buildStandard(pool).getMain().toFlatList();
        // Basic lands are dropped from both halves: they are rebalanced to the
        // swapped nonland cards' pips at the end.
        NonBasics chosen = NonBasics.of(standard);
        NonBasics remaining = NonBasics.of(poolMinus(pool, standard));
        swapTypeMatched(chosen, remaining, swapCount);
        return rebalanceLands(chosen.nonlandCards(), chosen.lands());
    }

    /**
     * A card list's nonbasic cards split by type: nonland cards, and nonbasic lands.
     * Both lists are mutable, so a swap can move cards between them in place.
     */
    record NonBasics(List<PaperCard> nonlandCards, List<PaperCard> lands) {

        static NonBasics of(List<PaperCard> cards) {
            NonBasics split = new NonBasics(new ArrayList<>(), new ArrayList<>());
            for (PaperCard card : cards) {
                if (BasicLands.isBasic(card)) {
                    continue;
                }
                boolean land = BasicLands.isLand(card);
                (land ? split.lands : split.nonlandCards).add(card);
            }
            return split;
        }

        int size() {
            return nonlandCards.size() + lands.size();
        }
    }

    /** {@code pool} with one copy of each of {@code taken} removed. */
    private static List<PaperCard> poolMinus(List<PaperCard> pool, List<PaperCard> taken) {
        List<PaperCard> remaining = new ArrayList<>(pool);
        for (PaperCard card : taken) {
            remaining.remove(card);
        }
        return remaining;
    }

    /**
     * Swap {@code swapCount} of {@code chosen}'s cards for {@code remaining}'s,
     * nonland cards only for nonland cards and nonbasic lands only for nonbasic lands. Each
     * swap picks uniformly from all of {@code chosen}; a pick whose type has no
     * replacement left still uses up a swap.
     */
    private void swapTypeMatched(NonBasics chosen, NonBasics remaining, int swapCount) {
        for (int swapsLeft = swapCount; swapsLeft > 0 && chosen.size() > 0; swapsLeft--) {
            int pick = random.nextInt(chosen.size());
            boolean nonland = pick < chosen.nonlandCards().size();
            List<PaperCard> from = nonland ? chosen.nonlandCards() : chosen.lands();
            List<PaperCard> replacements = nonland ? remaining.nonlandCards() : remaining.lands();
            if (replacements.isEmpty()) {
                continue;
            }
            from.remove(nonland ? pick : pick - chosen.nonlandCards().size());
            from.add(replacements.remove(random.nextInt(replacements.size())));
        }
    }

    Deck buildRandom(List<PaperCard> pool) {
        // Pick 23 random nonland cards from pool; non-basic lands in the pool are excluded
        List<PaperCard> nonlandPool = new ArrayList<>();
        for (PaperCard card : pool) {
            if (!BasicLands.isLand(card)) {
                nonlandPool.add(card);
            }
        }

        int pickCount = Math.min(RANDOM_DECK_NONLANDS, nonlandPool.size());
        List<PaperCard> chosen = new ArrayList<>(pickCount);
        List<PaperCard> mutablePool = new ArrayList<>(nonlandPool);
        for (int i = 0; i < pickCount; i++) {
            int idx = random.nextInt(mutablePool.size());
            chosen.add(mutablePool.remove(idx));
        }

        return rebalanceLands(chosen, List.of());
    }

    /**
     * Build a 40-card deck from the given nonland cards and non-basic lands by adding basic
     * lands proportional to the WUBRG mana pip counts of the nonland cards.
     *
     * <p>Note: {@code LimitedDeckBuilder.addLands()} is private and cannot be called
     * externally. Passing cards to {@code SealedDeckBuilder} as a pool re-selects a
     * subset rather than treating all cards as already chosen, producing severely
     * land-heavy decks. This method reimplements the pip-proportional allocation directly.
     *
     * @param nonlandCards        chosen nonland cards (creatures, instants, etc.)
     * @param nonbasicLands non-basic lands to retain unchanged from the standard deck
     * @return 40-card Deck
     */
    Deck rebalanceLands(List<PaperCard> nonlandCards, List<PaperCard> nonbasicLands) {
        int basicLandsNeeded = DECK_SIZE - nonlandCards.size() - nonbasicLands.size();
        if (basicLandsNeeded < 0) {
            throw new IllegalArgumentException("Cannot build a " + DECK_SIZE + "-card deck from "
                    + nonlandCards.size() + " nonland cards and " + nonbasicLands.size() + " non-basic lands");
        }

        List<PaperCard> cards = new ArrayList<>(nonlandCards);
        cards.addAll(nonbasicLands);
        cards.addAll(BasicLandAllocation.basicsFor(nonlandCards, basicLandsNeeded));
        return DeckMaterializer.deckOf(cards);
    }
}
