package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.card.CardStateName;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.spellability.SpellAbility;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static com.pricepredictor.connector.effects.RecordEvents.events;
import static com.pricepredictor.connector.effects.RecordPicks.only;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A Room spell's entry unlocks the door that was cast (709.5), which Forge
 * does as it moves the card onto the battlefield, outside any {@code
 * UnlockDoor} clause: the resolution's effect half writes it as a {@code
 * door_unlocked} on the Room.
 */
@ExtendWith(ForgeExtension.class)
class RoomEntryDoorTest {

    @TempDir
    Path tempDir;

    /** Bottomless Pool cast from your hand: the Room enters with that door unlocked, flagged once. */
    @Test
    void aRoomSpellsEntryUnlocksTheDoorCast() throws Throwable {
        Duel duel = Duel.inMainPhase();
        Game game = duel.game();
        Card room = TestBoard.inHand(game, duel.caster(), "Bottomless Pool // Locker Room");
        SpellAbility pool = room.getAllSpellAbilities().stream()
                .filter(sa -> sa.isSpell() && sa.getCardStateName() == CardStateName.LeftSplit)
                .findFirst().orElseThrow();
        pool.setActivatingPlayer(duel.caster());

        List<String> records = ShardRun.recordsWithClauseHook(tempDir, game, "for the resolution hook", () -> {
            game.getStack().addAndUnfreeze(pool);
            duel.resolve();
            TestBoard.nextStep(game);
        });

        Card entered = game.getCardState(room);
        assertTrue(entered.isInPlay() && entered.getUnlockedRooms().size() == 1, "the premise: one door unlocked");
        String half = only(records, "resolution", "cardsfolder/b/bottomless_pool_locker_room.txt");
        List<Map<String, Object>> unlocked = events(half).stream()
                .filter(event -> "door_unlocked".equals(RecordLines.asMap(event.get("params")).get("flag")))
                .toList();
        assertEquals(1, unlocked.size(), half);
        assertEquals(List.of(Refs.of(entered)), unlocked.get(0).get("subjects"), half);
    }
}
