package com.pricepredictor.connector.effects;

import com.google.common.eventbus.Subscribe;
import com.pricepredictor.connector.ForgeExtension;
import forge.game.card.Card;
import forge.game.event.GameEventCardStatsChanged;
import forge.game.phase.PhaseType;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static com.pricepredictor.connector.effects.SnapshotReading.entityOf;
import static com.pricepredictor.connector.effects.SnapshotReading.lines;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A card face down in exile (foretold) shows nothing of its real face but in
 * {@code real_face}, and every line of that face is inactive, at every point
 * of its being turned face up too: {@code Card.turnFaceUp} sets the face-up
 * state while the face-down flag still stands, and publishes the stats event
 * the collector reads on.
 */
@ExtendWith(ForgeExtension.class)
class SnapshotFaceDownExileTest {

    /** The entity of a card as rendered at each stats event of the turning up. */
    private static final class FramesAtStatsEvents {
        private final CharacterizationBoard board;
        private final Card card;
        final List<Map<String, Object>> frames = new ArrayList<>();

        FramesAtStatsEvents(CharacterizationBoard board, Card card) {
            this.board = board;
            this.card = card;
        }

        @Subscribe
        public void onStatsChanged(GameEventCardStatsChanged event) {
            frames.add(entityOf(board, card));
        }
    }

    /** The card in hand foretold by its own foretell ability, as the engine does it. */
    private static Card foretold(CharacterizationBoard board, String name) {
        Card inHand = board.hand(name, board.you);
        SpellAbility foretell = inHand.getAllSpellAbilities().stream()
                .filter(SpellAbility::isForetelling).findFirst().orElseThrow();
        foretell.setActivatingPlayer(board.you);
        foretell.resolve();
        return board.you.getCardsIn(ZoneType.Exile).getFirst();
    }

    /** The frames the stats events of turning a foretold card face up render. */
    private static List<Map<String, Object>> framesOfTurningUp(String name) {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card card = foretold(board, name);
        FramesAtStatsEvents frames = new FramesAtStatsEvents(board, card);
        board.game.subscribeToEvents(frames);
        assertTrue(card.turnFaceUp(null));
        return frames.frames.stream().filter(frame -> Boolean.TRUE.equals(frame.get("face_down"))).toList();
    }

    @Test
    void aForetoldCardCarriesItsRealFaceAsInactiveLines() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Map<String, Object> entity = entityOf(board, foretold(board, "Sarulf's Packmate"));

        assertEquals(List.of(), entity.get("subtypes"));
        assertEquals(List.of("wolf"), RecordLines.asMap(entity.get("real_face")).get("subtypes"));
        assertTrue(lines(entity).stream().allMatch(line -> Boolean.FALSE.equals(line.get("active"))),
                lines(entity).toString());
    }

    /** B55 point 1: Iron Verdict's printed lines read in force while the card turns up. */
    @Test
    void everyRealFaceLineOfATurningUpForetoldCardIsInactive() {
        List<Map<String, Object>> frames = framesOfTurningUp("Iron Verdict");

        assertFalse(frames.isEmpty(), "a stats event is published with the flag still set");
        for (Map<String, Object> frame : frames) {
            assertTrue(lines(frame).stream().allMatch(line -> Boolean.FALSE.equals(line.get("active"))),
                    lines(frame).toString());
        }
    }

    /** B55 point 2: Sarulf's Packmate shows no subtype of its own while it turns up. */
    @Test
    void aTurningUpForetoldCardShowsNoCharacteristicOfItsRealFace() {
        List<Map<String, Object>> frames = framesOfTurningUp("Sarulf's Packmate");

        assertFalse(frames.isEmpty(), "a stats event is published with the flag still set");
        for (Map<String, Object> frame : frames) {
            assertEquals(List.of(), frame.get("subtypes"), frame.toString());
            assertEquals(List.of("creature"), frame.get("types"), frame.toString());
            assertEquals("face_down", frame.get("face_state"));
            assertEquals(List.of("foretold"), frame.get("designations"));
            assertEquals("exile", frame.get("zone"));
            assertEquals("Sarulf's Packmate", RecordLines.asMap(frame.get("real_face")).get("name"));
        }
    }
}
