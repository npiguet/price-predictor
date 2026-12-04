package com.pricepredictor.connector;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * The {@code colors:} header line: written for a face whose {@code Colors:}
 * line states colors its mana cost does not give it, and for no other.
 */
@ExtendWith(ForgeExtension.class)
class StatedColorsTest {

    private final ConvertedCards cards = new ConvertedCards();

    /** The header lines of {@code card}'s first face, up to its first ability line. */
    private static List<String> headerOf(MultiCard card) {
        return card.faces().get(0).renderLines(0).stream()
                .filter(line -> line.owner() == null)
                .map(RenderedLine::text)
                .toList();
    }

    @Test
    void aColorIndicatorWithNoManaCostIsWritten() {
        MultiCard vision = cards.convertFromFile("a/ancestral_vision.txt");
        assertEquals(List.of("name: ancestral vision", "colors: blue", "types: sorcery"),
                headerOf(vision));
    }

    @Test
    void aColoredLandStatesItsColor() {
        MultiCard arbor = cards.convertFromFile("d/dryad_arbor.txt");
        assertEquals(List.of("name: dryad arbor", "colors: green",
                "types: creature land forest dryad", "power toughness: 1/1"), headerOf(arbor));
    }

    @Test
    void aTokenScriptStatesItsColors() {
        // Forge's tokenscripts/ajanis_pridemate.txt, abilities left out.
        MultiCard token = cards.convert(
                "Name:Ajani's Pridemate",
                "ManaCost:no cost",
                "Colors:white",
                "Types:Creature Cat Soldier",
                "PT:2/2");
        assertEquals("white", token.faces().get(0).colors());
        assertEquals("colors: white", headerOf(token).get(1));
    }

    @Test
    void allColorsAreSpelledInWubrgOrder() {
        // Forge's tokenscripts/all_1_1_a_stained_glass.txt, text left out.
        MultiCard token = cards.convert(
                "Name:Stained Glass Token",
                "ManaCost:no cost",
                "Colors:all",
                "Types:Artifact Creature Stained Glass",
                "PT:1/1");
        assertEquals("white blue black red green", token.faces().get(0).colors());
    }

    @Test
    void aColoredCostStatedColorlessIsSpelledColorless() {
        MultiCard spell = cards.convert(
                "Name:Test Spell",
                "ManaCost:2 R",
                "Colors:colorless",
                "Types:Instant");
        assertEquals("colorless", spell.faces().get(0).colors());
    }

    @Test
    void aCharacteristicDefiningColorlessOverridesTheCost() {
        // Ghostfire: {2}{R}, "CARDNAME is colorless." (SetColor$ Colorless).
        assertEquals("colorless", cards.face("g/ghostfire.txt").colors());
    }

    @Test
    void aCharacteristicDefiningAllColorsOverridesAGenericCost() {
        // Transguild Courier: {4}, "CARDNAME is all colors." (SetColor$ All).
        MultiCard courier = cards.convertFromFile("t/transguild_courier.txt");
        assertEquals("white blue black red green", courier.faces().get(0).colors());
        assertEquals("colors: white blue black red green", headerOf(courier).get(2));
    }

    @Test
    void aSelfColorStaticInEveryZoneOverridesTheCost() {
        // Fallaji Wayfarer: {2}{G}, "CARDNAME is all colors." (EffectZone$ All |
        // Affected$ Card.Self | CharacteristicDefining$ False | SetColor$ All).
        MultiCard wayfarer = cards.convertFromFile("f/fallaji_wayfarer.txt");
        assertEquals("white blue black red green", wayfarer.faces().get(0).colors());
        assertEquals("colors: white blue black red green", headerOf(wayfarer).get(2));
    }

    @Test
    void aConditionalSelfColorStaticStatesNoColor() {
        // Possessed Aven: {2}{U}{U}, black only with threshold (Condition$ Threshold).
        assertNull(cards.face("p/possessed_aven.txt").colors());
    }

    @Test
    void aBackFaceWithNoCostTakesItsCharacteristicDefiningColors() {
        MultiCard alara = cards.convertFromFile("i/invasion_of_alara_awaken_the_maelstrom.txt");
        assertNull(alara.faces().get(0).colors());
        assertEquals("white blue black red green", alara.faces().get(1).colors());
    }

    @Test
    void aChosenColorIsNoStatedColor() {
        // Clara Oswald: SetColor$ ChosenColor, a color only a commander has.
        assertNull(cards.face("c/clara_oswald.txt").colors());
    }

    @Test
    void noCostStatedColorlessIsNotWritten() {
        MultiCard token = cards.convert(
                "Name:Test Construct",
                "ManaCost:no cost",
                "Colors:colorless",
                "Types:Artifact Creature Construct",
                "PT:1/1");
        assertNull(token.faces().get(0).colors());
    }

    @Test
    void aDevoidCardStatesNoColors() {
        CardFace face = cards.face("a/abstruse_interference.txt");
        assertNull(face.colors());
    }

    @Test
    void aPlainCardStatesNoColors() {
        MultiCard bears = cards.convertFromFile("g/grizzly_bears.txt");
        assertEquals(List.of("name: grizzly bears", "mana cost: {1}{G}",
                "types: creature bear", "power toughness: 2/2"), headerOf(bears));
    }

    @Test
    void aColorlessCostWithAStatedColorIsWritten() {
        CardFace kobolds = cards.face("c/crimson_kobolds.txt");
        assertEquals("red", kobolds.colors());
    }

    @Test
    void aColorsLineRepeatingTheCostsColorsIsNotWritten() {
        // Tok-Tok, Volcano Born: ManaCost:3 R and Colors:red.
        MultiCard akki = cards.convertFromFile("a/akki_lavarunner_tok_tok_volcano_born.txt");
        assertEquals("tok-tok, volcano born", akki.faces().get(1).name());
        assertNull(akki.faces().get(1).colors());
    }

    @Test
    void aMeldedFaceFromThePartnersScriptStatesItsColors() {
        MultiCard mightstone = cards.convertFromFile("t/the_mightstone_and_weakstone.txt");
        assertEquals("white blue", mightstone.faces().get(1).colors());
    }

    @Test
    void onlyTheFaceThatStatesColorsGetsTheLine() {
        MultiCard ranger = cards.convertFromFile("d/daybreak_ranger_nightfall_predator.txt");
        assertNull(ranger.faces().get(0).colors());
        assertEquals("green", ranger.faces().get(1).colors());
    }
}
