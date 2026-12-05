package com.pricepredictor.connector;

import forge.StaticData;
import forge.card.CardEdition;
import forge.item.SealedTemplate;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

@ExtendWith(ForgeExtension.class)
class BoosterTemplatesTest {

    /**
     * Every set Forge's booster map holds resolves to the same template here.
     *
     * <p>The map holds only Draft templates under a bare set code (other
     * booster types carry an affix), so the edition's Draft template is the
     * whole lookup, and no set the map knew is lost by reading the edition.
     */
    @Test
    void everySetTheBoosterMapHoldsResolvesToTheSameTemplate() {
        List<String> differing = new ArrayList<>();
        for (CardEdition edition : StaticData.instance().getEditions()) {
            String code = edition.getCode();
            SealedTemplate mapped = StaticData.instance().getBoosters().get(code);
            if (mapped != null && BoosterTemplates.forSet(code).orElse(null) != mapped) {
                differing.add(code);
            }
        }
        assertTrue(differing.isEmpty(), "resolved differently: " + differing);
    }

    /** An alias names the set it is an alias of: {@code CON} is Conflux, {@code CFX}. */
    @Test
    void anAliasResolvesToItsSetsTemplate() {
        SealedTemplate conflux = BoosterTemplates.forSet("CFX").orElseThrow();

        assertSame(conflux, BoosterTemplates.forSet("CON").orElseThrow());
    }

    @Test
    void anAliasIsCanonicalizedAndAPlainOrUnknownCodeIsNot() {
        assertEquals("CFX", BoosterTemplates.canonicalCode("CON"));
        assertEquals("CFX", BoosterTemplates.canonicalCode("CFX"));
        assertEquals("XXXXUNKNOWN", BoosterTemplates.canonicalCode("XXXXUNKNOWN"));
    }

    @Test
    void anUnknownSetHasNoTemplate() {
        assertEquals(Optional.empty(), BoosterTemplates.forSet("XXXXUNKNOWN"));
        assertEquals(Optional.empty(), BoosterTemplates.forSet(null));
    }

    @Test
    void sealedLegalSetsExcludeFunnySets() {
        List<String> sealedLegalSets = BoosterTemplates.sealedLegalSets();

        // Known un-sets that must be excluded
        List<String> unsets = List.of("UGL", "UNH", "UST", "UND", "UNF");
        for (String unset : unsets) {
            assertFalse(sealedLegalSets.contains(unset),
                    "Un-set " + unset + " must not be in sealed-legal sets");
        }
    }

    @Test
    void sealedLegalSetsIncludeKnownSealedSets() {
        List<String> sealedLegalSets = BoosterTemplates.sealedLegalSets();

        // Well-known sets that should be in the sealed-legal list
        List<String> expectedSets = List.of("RVR", "MH3", "BLB");
        for (String set : expectedSets) {
            assertTrue(sealedLegalSets.contains(set),
                    "Known set " + set + " should be in sealed-legal sets");
        }
    }

    /**
     * Sets Forge types {@code ONLINE} are not sealed-legal, whatever their
     * booster: the MTGO-only Vintage Masters and Amonkhet Remastered, and
     * Arena's Alchemy: Murders at Karlov Manor.
     */
    @Test
    void sealedLegalSetsExcludeOnlineSets() {
        List<String> sealedLegalSets = BoosterTemplates.sealedLegalSets();

        for (String set : List.of("VMA", "AKR", "YMKM")) {
            assertTrue(BoosterTemplates.forSet(set).isPresent(), set + " has a booster in Forge");
            assertFalse(sealedLegalSets.contains(set),
                    "Online set " + set + " must not be in sealed-legal sets");
        }
    }

    /**
     * A digital release Forge types otherwise is sealed-legal: Pioneer
     * Masters, Arena reprints of paper cards, is typed {@code REPRINT}.
     */
    @Test
    void sealedLegalSetsKeepPioneerMasters() {
        assertTrue(BoosterTemplates.sealedLegalSets().contains("PIO"),
                "PIO must be in sealed-legal sets");
    }

    /**
     * A play-booster set (Murders at Karlov Manor, which has no draft
     * booster) and an old paper set whose only booster is its default one
     * (Limited Edition Alpha) are sealed-legal.
     */
    @Test
    void sealedLegalSetsIncludePlayBoosterAndOldPaperSets() {
        List<String> sealedLegalSets = BoosterTemplates.sealedLegalSets();

        for (String set : List.of("MKM", "LEA")) {
            assertTrue(sealedLegalSets.contains(set), set + " should be in sealed-legal sets");
        }
    }

    @Test
    void sealedLegalSetsExcludeSmallBoosterSets() {
        List<String> sealedLegalSets = BoosterTemplates.sealedLegalSets();

        // Legacy sets whose original boosters held only 8 cards are too small
        // for a realistic sealed pool. Must be excluded.
        List<String> tinyBoosterSets = List.of("DRK", "FEM");
        for (String set : tinyBoosterSets) {
            assertFalse(sealedLegalSets.contains(set),
                    "Small-booster set " + set + " must not be in sealed-legal sets");
        }
    }
}
