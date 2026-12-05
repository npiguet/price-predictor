package com.pricepredictor.connector.effects.directed.rules;

import com.pricepredictor.connector.effects.directed.Application;
import com.pricepredictor.connector.effects.directed.Binding;
import com.pricepredictor.connector.effects.directed.DirectedRule;
import com.pricepredictor.connector.effects.directed.ForcedPlay;
import com.pricepredictor.connector.effects.directed.ForkOperation;
import com.pricepredictor.connector.effects.directed.Role;
import com.pricepredictor.connector.effects.directed.operations.RemovePermanentOperation;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardLists;
import forge.game.keyword.Keyword;
import forge.game.keyword.KeywordInterface;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.Arrays;
import java.util.List;
import java.util.Optional;

/**
 * 607.2k, champion's return ability returns only the card its own exile
 * ability exiled, on scenario {@code 607.2k-1}: A casts Changeling Hero and
 * champions Grizzly Bears, which returns when B exiles the Hero.
 *
 * <p>The base board, read at a boundary: a main phase of the active player
 * begins, it holds a card with champion that it has the mana to cast, and it
 * controls exactly one other permanent of the type the card champions. It
 * binds the active player, that permanent and the card.
 *
 * <p>Scenario variant {@code no_creature_to_champion} ({@code remove_permanent}): the
 * permanent is not on the battlefield, so the champion ability exiles nothing,
 * the card is sacrificed, and nothing ever returns. The fork forces the
 * card's cast (FR-010b), which Forge's AI does not make with nothing to
 * champion.
 */
public final class Champion {

    public static final String RULE = "607.2k";
    static final String SCENARIO = "607.2k-1";
    static final String NO_CREATURE_TO_CHAMPION = "no_creature_to_champion";

    private static final Role<Player> PLAYER = Role.player("player");
    private static final Role<Card> CREATURE = Role.card("creature");
    private static final Role<Card> CARD = Role.card("card");

    private Champion() {
    }

    public static DirectedRule rule() {
        return DirectedRule.of(RULE, SCENARIO, Champion::bind, new DirectedRule.Variant(NO_CREATURE_TO_CHAMPION,
                new Application(ForkOperation.REMOVE_PERMANENT,
                        fork -> new RemovePermanentOperation(fork.card(CREATURE)))
                        .forcing(ForcedPlay.cast(PLAYER, CARD))));
    }

    static Optional<Binding> bind(Game live) {
        if (!Boards.atMainPhase(live)) {
            return Optional.empty();
        }
        Player active = Boards.active(live);
        return Scan.handCard(active, card -> soleCandidate(card, active).isPresent())
                .flatMap(card -> soleCandidate(card, active).map(creature -> Binding.empty()
                        .with(PLAYER, active).with(CREATURE, creature).with(CARD, card)));
    }

    /** The one permanent the first champion keyword of the card that has exactly one candidate could exile. */
    private static Optional<Card> soleCandidate(Card card, Player active) {
        return card.getKeywords(Keyword.CHAMPION).stream()
                .map(champion -> championable(champion, card, active))
                .filter(candidates -> candidates.size() == 1)
                .map(candidates -> candidates.get(0))
                .findFirst();
    }

    /**
     * The permanents {@code player} controls that the champion keyword of
     * {@code card} could exile, its types read as Forge's champion trigger
     * reads them ({@code Champion:Creature}, {@code Champion:Faerie}).
     */
    static List<Card> championable(KeywordInterface champion, Card card, Player player) {
        String[] parts = champion.getOriginal().split(":");
        if (parts.length < 2) {
            return List.of();
        }
        String[] valid = Arrays.stream(parts[1].split(",")).map(type -> type + ".YouCtrl+Other")
                .toArray(String[]::new);
        return CardLists.getValidCards(player.getCardsIn(ZoneType.Battlefield), valid, player, card, null);
    }
}
