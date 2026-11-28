package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.game.card.Card;
import forge.game.phase.PhaseType;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

/**
 * A keyword a resolved effect grants to a Clone has no line: it keys to
 * nothing and reads granted by an effect. Only a keyword the Clone's own
 * copy effect added as an exception (707.9b) keys to that effect's line,
 * the Changeling Moritte of the Frost adds beside the one it copies.
 */
@ExtendWith(ForgeExtension.class)
class PumpedCopyKeywordKeyTest {

    /**
     * Moritte of the Frost enters as a copy of Littjara Glade-Warden, then
     * Make a Stand resolves: the copy's Changeling keys to the Glade-Warden's
     * keyword 0, printed, and its Indestructible, which the pump granted, has
     * no key.
     */
    @Test
    void anIndestructibleAPumpGrantsToACopyKeysToNothing() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card glade = board.battlefield("Littjara Glade-Warden", board.you);
        Card moritte = entersAsACopy(board, "Moritte of the Frost", glade);
        board.resolve(board.spell(board.hand("Make a Stand", board.you), board.you), board.you);

        List<Map<String, Object>> keywords = keywordLines(board, moritte);
        Map<String, Object> changeling = only(keywords, "Changeling");
        assertEquals(false, changeling.get("granted"), changeling.toString());
        assertEquals(List.of(Map.of("script_file", "cardsfolder/l/littjara_glade_warden.txt", "face", 0L,
                "trait_kind", "keyword", "index_within_kind", 0L)), changeling.get("keys"), changeling.toString());
        Map<String, Object> indestructible = only(keywords, "Indestructible");
        assertEquals(true, indestructible.get("granted"), indestructible.toString());
        assertEquals("effect", indestructible.get("grant"), indestructible.toString());
        assertEquals(List.of(), indestructible.get("keys"), indestructible.toString());
    }

    private static Card entersAsACopy(CharacterizationBoard board, String copier, Card copied) {
        Card inHand = board.hand(copier, board.you);
        board.resolve(board.spell(inHand, board.you), board.you);
        Card entered = board.game.getCardsIn(ZoneType.Battlefield).stream()
                .filter(card -> card.getId() == inHand.getId()).findFirst().orElseThrow();
        assertSame(copied, ProvenanceResolver.copyStatesOf(entered.getCurrentState()).getOrigin(),
                copier + " entered as a copy of " + copied);
        return entered;
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> keywordLines(CharacterizationBoard board, Card card) {
        List<Map<String, Object>> lines = (List<Map<String, Object>>) RecordLines.parse(
                EntityJson.render(board.game, card, StaticSuppression.NONE)).get("lines");
        return lines.stream().filter(line -> "keyword".equals(line.get("kind"))).toList();
    }

    private static Map<String, Object> only(List<Map<String, Object>> lines, String fragment) {
        List<Map<String, Object>> found = lines.stream()
                .filter(line -> fragment.equals(line.get("fragment"))).toList();
        assertEquals(1, found.size(), fragment + " in " + lines);
        return found.get(0);
    }
}
