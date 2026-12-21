package com.pricepredictor.connector;

import forge.deck.Deck;
import forge.item.PaperCard;

import java.util.List;

/**
 * Plays one drawn pairing and appends the result as a match-outcome row.
 *
 * <p>A {@code deck} drafter entry plays the deck the corpus recorded for it. A
 * {@code pool} entry's deck is built from its draft pool by the same builder Forge
 * uses for a drafted pool, {@link forge.gamemodes.limited.BoosterDeckBuilder}, so the
 * same drafted cards can be compared under two builders. Either way the row records
 * the deck <em>as played</em>, never the pool.
 *
 * <p>Unlike {@link PlaytestMatchPlayer} nothing here is positionally aligned
 * with an input file, so a pairing that throws simply writes no row — there is
 * no filler outcome to keep line counts in step, and a fabricated row would
 * corrupt the tally.
 *
 * <p>{@link ForgeEnvironmentInitializer#initialize()} must have been called
 * before use.
 */
public class DraftGamePlayer {

    private final GamePlayer gamePlayer;
    private final CorpusWriter<MatchResult> writer;
    private final DeckBuilder deckBuilder;
    private final String runId;

    public DraftGamePlayer(GamePlayer gamePlayer, CorpusWriter<MatchResult> writer, String runId) {
        this(gamePlayer, writer, new DeckBuilder(), runId);
    }

    DraftGamePlayer(
            GamePlayer gamePlayer,
            CorpusWriter<MatchResult> writer,
            DeckBuilder deckBuilder,
            String runId) {
        this.gamePlayer = gamePlayer;
        this.writer = writer;
        this.deckBuilder = deckBuilder;
        this.runId = runId;
    }

    /**
     * Play one pairing and append its row.
     *
     * @return the row written, for tests and logging
     */
    public MatchResult play(PodTableIndex.Pairing pairing) {
        Deck deckA = resolveDeck(pairing.a());
        Deck deckB = resolveDeck(pairing.b());

        GamePlayer.PlayedMatch played = gamePlayer.playMatch(deckA, deckB);

        MatchResult result = MatchResult.of(
                new MatchResult.Matchup(
                        runId,
                        pairing.a().setCode(),
                        pairing.a().label(),
                        pairing.b().label(),
                        DeckMaterializer.names(deckA),
                        DeckMaterializer.names(deckB)),
                played);

        writer.write(result);
        return result;
    }

    /**
     * Why a drafter entry with a name Forge cannot resolve is refused. The row
     * this match would write is a tally entry for a drafter's deck; played
     * short, it would credit or blame the agent for a deck it never drafted.
     * Refusing writes no row, the outcome the class contract already gives a
     * pairing that throws.
     */
    static final String UNRESOLVED_DRAFTER_ENTRY =
            "A draft-game row records the drafter's deck, so a short deck "
                    + "would put a result in the tally for a deck nobody drafted.";

    /**
     * A {@code deck} drafter entry plays what the corpus recorded; a {@code pool}
     * entry's deck comes from Forge's own draft builder.
     *
     * <p>The pool arrives in pick order and must stay that way — {@code buildDrafted}
     * replays it to recover the colours the drafter committed to while drafting.
     */
    private Deck resolveDeck(PodTableIndex.DrafterEntry entry) {
        List<PaperCard> cards = DeckMaterializer.resolve(
                entry.cardNames(), DeckMaterializer.UnresolvedPolicy.FAIL, UNRESOLVED_DRAFTER_ENTRY);
        if (entry.isPool()) {
            return deckBuilder.buildDrafted(cards);
        }
        return DeckMaterializer.deckOf(cards);
    }
}
