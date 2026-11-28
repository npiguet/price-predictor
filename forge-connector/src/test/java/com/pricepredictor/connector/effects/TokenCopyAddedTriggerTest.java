package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.ai.simulation.GameCopier;
import forge.game.ability.AbilityKey;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.phase.PhaseType;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * The triggers a token copy's copy effect adds: an {@code AtEOTTrig$}
 * sacrifice or exile, an {@code AddTriggers$} trigger. Each keys to the line
 * that made the copy and is granted by an effect, as a keyword that copy
 * effect adds is; the trigger the token copies keys into the copied card's
 * script and is printed.
 */
@ExtendWith(ForgeExtension.class)
class TokenCopyAddedTriggerTest {

    private static final String VISIONARYS = "cardsfolder/e/elvish_visionary.txt";

    /**
     * Minion Reflector's trigger copies Elvish Visionary: the token's draw
     * trigger keys to the Visionary's trigger 0, printed; the end-step
     * sacrifice its copy effect adds keys to the Reflector's trigger 0,
     * granted by an effect, on the live board and on a fork of it.
     */
    @Test
    void anEndStepTriggerMinionReflectorsCopyEffectAddsKeysToItsTrigger() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card visionary = board.battlefield("Elvish Visionary", board.you);
        Card reflector = board.battlefield("Minion Reflector", board.you);
        SpellAbility copy = reflector.getTriggers().get(0).ensureAbility();
        copy.setTriggeringObject(AbilityKey.Card, visionary);
        board.resolve(copy, board.you);

        Map<String, Object> reflectors = key("cardsfolder/m/minion_reflector.txt", "trigger", 0);
        assertAddedBesidePrinted(board, reflectors);
        assertAddedBesidePrinted(CharacterizationBoard.on(new GameCopier(board.game).makeCopy()), reflectors);
    }

    /**
     * Heat Shimmer copies Elvish Visionary: the token's draw trigger keys to
     * the Visionary's trigger 0, printed; the end-step exile Heat Shimmer
     * adds keys to its spell, granted by an effect.
     */
    @Test
    void anEndStepTriggerHeatShimmersCopyEffectAddsKeysToItsSpell() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card visionary = board.battlefield("Elvish Visionary", board.you);
        SpellAbility shimmer = board.spell(board.hand("Heat Shimmer", board.you), board.you);
        shimmer.resetTargets();
        shimmer.getTargets().add(visionary);
        board.resolve(shimmer, board.you);

        assertAddedBesidePrinted(board, key("cardsfolder/h/heat_shimmer.txt", "spell", 0));
    }

    /**
     * Norin and Feldon copy an Elvish Visionary card in the graveyard
     * "except it ... has" two triggers ({@code AddTriggers$}): each keys to
     * Norin and Feldon's copying ability, granted by an effect, beside the
     * Visionary's printed draw trigger.
     */
    @Test
    void theTriggersAnAddTriggersTokenCopyEffectAddsKeyToItsAbility() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card visionary = board.graveyard("Elvish Visionary", board.you);
        Card norin = board.battlefield("Norin and Feldon", board.you);
        SpellAbility copy = norin.getSpellAbilities().stream()
                .filter(ability -> ability.getApi() == ApiType.CopyPermanent)
                .findFirst().orElseThrow();
        copy.resetTargets();
        copy.getTargets().add(visionary);
        board.resolve(copy, board.you);
        Map<String, Object> copyLine = key(ProvenanceResolver.of(copy));

        List<Map<String, Object>> triggers = triggersOf(board, tokenCopy(board));
        assertEquals(3, triggers.size(), triggers.toString());
        assertPrinted(VISIONARYS, only(triggers, key(VISIONARYS, "trigger", 0)));
        List<Map<String, Object>> added = triggers.stream()
                .filter(line -> List.of(copyLine).equals(line.get("keys"))).toList();
        assertEquals(2, added.size(), triggers.toString());
        added.forEach(TokenCopyAddedTriggerTest::assertGrantedByAnEffect);
    }

    /**
     * Kiki-Jiki copies the token Minion Reflector's trigger made of Elvish
     * Visionary: the second token holds the trigger the first one's copy
     * effect added, which keys to the Reflector's trigger 0, granted by an
     * effect, as it does on the first token; Kiki-Jiki added none.
     */
    @Test
    void anEndStepTriggerATokenCopyOfATokenCopyHoldsKeysToTheLineThatAddedIt() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card visionary = board.battlefield("Elvish Visionary", board.you);
        Card reflector = board.battlefield("Minion Reflector", board.you);
        SpellAbility first = reflector.getTriggers().get(0).ensureAbility();
        first.setTriggeringObject(AbilityKey.Card, visionary);
        board.resolve(first, board.you);
        Card firstToken = tokenCopy(board);
        Card kiki = board.battlefield("Kiki-Jiki, Mirror Breaker", board.you);
        SpellAbility second = board.ability(kiki, ApiType.CopyPermanent);
        second.resetTargets();
        second.getTargets().add(firstToken);
        board.resolve(second, board.you);
        Card secondToken = board.game.getCardsIn(ZoneType.Battlefield).stream()
                .filter(card -> card.isToken() && card != firstToken).findFirst().orElseThrow();
        assertEquals("Elvish Visionary", secondToken.getName());

        List<Map<String, Object>> triggers = triggersOf(board, secondToken);
        assertEquals(2, triggers.size(), triggers.toString());
        assertPrinted(VISIONARYS, only(triggers, key(VISIONARYS, "trigger", 0)));
        assertGrantedByAnEffect(only(triggers, key("cardsfolder/m/minion_reflector.txt", "trigger", 0)));
    }

    // ── the token ───────────────────────────────────────────────────────

    /** That the token copy shows the Visionary's trigger printed and one keyed to {@code copyLine}, granted. */
    private static void assertAddedBesidePrinted(CharacterizationBoard board, Map<String, Object> copyLine) {
        List<Map<String, Object>> triggers = triggersOf(board, tokenCopy(board));
        assertEquals(2, triggers.size(), triggers.toString());
        assertPrinted(VISIONARYS, only(triggers, key(VISIONARYS, "trigger", 0)));
        assertGrantedByAnEffect(only(triggers, copyLine));
    }

    private static Card tokenCopy(CharacterizationBoard board) {
        return board.game.getCardsIn(ZoneType.Battlefield).stream()
                .filter(card -> card.isToken() && "Elvish Visionary".equals(card.getName()))
                .findFirst().orElseThrow();
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> triggersOf(CharacterizationBoard board, Card card) {
        List<Map<String, Object>> lines = (List<Map<String, Object>>) RecordLines.parse(
                EntityJson.render(board.game, card, StaticSuppression.NONE)).get("lines");
        return lines.stream().filter(line -> "trigger".equals(line.get("kind"))).toList();
    }

    private static Map<String, Object> only(List<Map<String, Object>> lines, Map<String, Object> key) {
        List<Map<String, Object>> found = lines.stream()
                .filter(line -> List.of(key).equals(line.get("keys"))).toList();
        assertEquals(1, found.size(), key + " in " + lines);
        return found.get(0);
    }

    private static void assertPrinted(String script, Map<String, Object> line) {
        assertEquals(false, line.get("granted"), script + ": " + line);
        assertFalse(line.containsKey("grant"), line.toString());
    }

    private static void assertGrantedByAnEffect(Map<String, Object> line) {
        assertEquals(true, line.get("granted"), line.toString());
        assertEquals("effect", line.get("grant"), line.toString());
    }

    /** A key as a line's {@code keys} member spells it. */
    private static Map<String, Object> key(String script, String kind, int index) {
        return Map.of("script_file", script, "face", 0L, "trait_kind", kind, "index_within_kind", (long) index);
    }

    private static Map<String, Object> key(ProvenanceKey key) {
        return key(key.scriptFile(), key.traitKind().wireName(), key.indexWithinKind());
    }
}
