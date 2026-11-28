package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.game.ability.ApiType;
import forge.game.ability.effects.CharmEffect;
import forge.game.card.Card;
import forge.game.phase.PhaseType;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The lines a copy copies from a card under a type change: a changeling's
 * (Forge applies changeling as a type change on the card), an animated
 * creature's. A copied line keeps the copied card's state in Forge, whose
 * own lists hold the copied card's lines, not the copy's; the copy prints
 * what it copies (707.2) whether it entered as the copy or became one through
 * a resolved effect, so each copied line keys into the copied card's script
 * and is printed. A keyword another card's copy effect adds stays granted.
 */
@ExtendWith(ForgeExtension.class)
class BecomesACopyLineTest {

    private static final String WARDENS = "cardsfolder/l/littjara_glade_warden.txt";
    private static final String GOATS = "cardsfolder/p/possessed_goat.txt";

    private static final Predicate<Map<String, Object>> ACTIVATED = line -> "activated".equals(line.get("kind"));

    /**
     * Cytoshape makes Grizzly Bears a copy of Littjara Glade-Warden, a
     * changeling, until end of turn (the Warden is the creature the AI rates
     * best to copy): the Bears' activated ability and Changeling key into the
     * Warden's script and are printed.
     */
    @Test
    void aPermanentACopyEffectMakesACopyOfAChangelingPrintsTheLinesItCopies() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        board.battlefield("Littjara Glade-Warden", board.you);
        Card bears = board.battlefield("Grizzly Bears", board.you);
        SpellAbility cytoshape = board.spell(board.hand("Cytoshape", board.you), board.you);
        cytoshape.resetTargets();
        cytoshape.getTargets().add(bears);
        board.resolve(cytoshape, board.you);
        board.game.getAction().checkStaticAbilities();
        assertEquals("Littjara Glade-Warden", bears.getName(), "the Bears are a copy of the Warden");

        List<Map<String, Object>> lines = linesOf(board, bears);
        assertPrintedInto(WARDENS, only(lines, ACTIVATED));
        assertPrintedInto(WARDENS, only(lines, line -> "Changeling".equals(line.get("fragment"))));
    }

    /**
     * Possessed Goat's ability makes it a black Demon, then Silent
     * Hallcreeper's combat damage trigger, its third mode chosen, makes the
     * Hallcreeper a copy of the Goat: the Hallcreeper's one activated ability
     * keys into the Goat's script and is printed, as on the Goat.
     */
    @Test
    void aPermanentItsOwnTriggerMakesACopyOfAnAnimatedCreaturePrintsTheLineItCopies() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card goat = board.battlefield("Possessed Goat", board.you);
        board.resolve(board.ability(goat, ApiType.PutCounter), board.you);
        board.game.getAction().checkStaticAbilities();
        assertTrue(goat.getType().hasCreatureType("Demon"), "the Goat is a Demon");
        Card hallcreeper = board.battlefield("Silent Hallcreeper", board.you);
        SpellAbility charm = hallcreeper.getTriggers().get(0).ensureAbility();
        charm.setActivatingPlayer(board.you);
        AbilitySub copyMode = CharmEffect.makePossibleOptions(charm).stream()
                .filter(mode -> mode.getApi() == ApiType.Clone).findFirst().orElseThrow();
        CharmEffect.chainAbilities(charm, new ArrayList<>(List.of(copyMode)));
        charm.getSubAbility().getTargets().add(goat);
        board.resolve(charm, board.you);
        board.game.getAction().checkStaticAbilities();
        assertEquals("Possessed Goat", hallcreeper.getName(), "the Hallcreeper is a copy of the Goat");

        assertPrintedInto(GOATS, only(linesOf(board, hallcreeper), ACTIVATED));
        assertPrintedInto(GOATS, only(linesOf(board, goat), ACTIVATED));
    }

    /**
     * Moritte of the Frost enters as a copy of Littjara Glade-Warden: its
     * activated ability keys into the Warden's script and is printed.
     */
    @Test
    void aCopyThatEntersAsACopyOfAChangelingPrintsTheLineItCopies() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        board.battlefield("Littjara Glade-Warden", board.you);
        Card inHand = board.hand("Moritte of the Frost", board.you);
        board.resolve(board.spell(inHand, board.you), board.you);
        board.game.getAction().checkStaticAbilities();
        Card moritte = board.game.getCardsIn(ZoneType.Battlefield).stream()
                .filter(card -> card.getId() == inHand.getId()).findFirst().orElseThrow();
        assertEquals("Littjara Glade-Warden", moritte.getName(), "Moritte entered as a copy of the Warden");

        assertPrintedInto(WARDENS, only(linesOf(board, moritte), ACTIVATED));
    }

    /**
     * Kiki-Jiki makes a token copy of Guardian Gladewalker, a changeling:
     * the token's enters trigger keys into the Gladewalker's script and is
     * printed.
     */
    @Test
    void aTokenCopyOfAChangelingPrintsTheLineItCopies() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card gladewalker = board.battlefield("Guardian Gladewalker", board.you);
        Card kiki = board.battlefield("Kiki-Jiki, Mirror Breaker", board.you);
        SpellAbility copy = board.ability(kiki, ApiType.CopyPermanent);
        copy.resetTargets();
        copy.getTargets().add(gladewalker);
        board.resolve(copy, board.you);
        board.game.getAction().checkStaticAbilities();
        Card token = board.game.getCardsIn(ZoneType.Battlefield).stream()
                .filter(card -> card.isToken() && "Guardian Gladewalker".equals(card.getName()))
                .findFirst().orElseThrow();

        assertPrintedInto("cardsfolder/g/guardian_gladewalker.txt",
                only(linesOf(board, token), line -> "trigger".equals(line.get("kind"))));
    }

    /**
     * March from Velis Vel makes Azorius Guildgate, a Gate, a copy of
     * Littjara Glade-Warden with haste until end of turn: the Guildgate's
     * activated ability keys into the Warden's script and is printed, and the
     * Haste March's copy effect adds is granted by an effect.
     */
    @Test
    void aKeywordAnotherCardsCopyEffectAddsStaysGrantedBesideThePrintedLines() {
        CharacterizationBoard board = CharacterizationBoard.empty(PhaseType.MAIN1);
        Card warden = board.battlefield("Littjara Glade-Warden", board.you);
        Card gate = board.battlefield("Azorius Guildgate", board.you);
        Card march = board.hand("March from Velis Vel", board.you);
        SpellAbility spell = board.spell(march, board.you);
        march.setChosenType("Gate");
        AbilitySub copy = spell.getSubAbility();
        copy.resetTargets();
        copy.getTargets().add(warden);
        board.resolve(copy, board.you);
        board.game.getAction().checkStaticAbilities();
        assertEquals("Littjara Glade-Warden", gate.getName(), "the Guildgate is a copy of the Warden");

        List<Map<String, Object>> lines = linesOf(board, gate);
        assertPrintedInto(WARDENS, only(lines, ACTIVATED));
        Map<String, Object> haste = only(lines, line -> "Haste".equals(line.get("fragment")));
        assertEquals(true, haste.get("granted"), haste.toString());
        assertEquals("effect", haste.get("grant"), haste.toString());
    }

    // ── reading the lines ───────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> linesOf(CharacterizationBoard board, Card card) {
        return (List<Map<String, Object>>) RecordLines.parse(
                EntityJson.render(board.game, card, StaticSuppression.NONE)).get("lines");
    }

    private static Map<String, Object> only(List<Map<String, Object>> lines, Predicate<Map<String, Object>> matches) {
        List<Map<String, Object>> found = lines.stream().filter(matches).toList();
        assertEquals(1, found.size(), lines.toString());
        return found.get(0);
    }

    /** That the line is printed and every key it carries names {@code script}. */
    private static void assertPrintedInto(String script, Map<String, Object> line) {
        assertEquals(false, line.get("granted"), line.toString());
        assertFalse(line.containsKey("grant"), line.toString());
        List<?> keys = (List<?>) line.get("keys");
        assertFalse(keys.isEmpty(), line.toString());
        keys.forEach(key -> assertEquals(script, ((Map<?, ?>) key).get("script_file"), line.toString()));
    }
}
