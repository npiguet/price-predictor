package com.pricepredictor.connector;

import forge.StaticData;
import forge.card.CardEdition;
import forge.item.SealedTemplate;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;

/** Which booster a set's packs are opened from, for the pool, match and draft workers. */
final class BoosterTemplates {

    private BoosterTemplates() {
    }

    /**
     * The booster type every worker opens. Forge keys an edition's templates
     * by type and files the edition's {@code Booster=} line under this one:
     * the set's draft booster, its play booster, or (old sets) its only
     * booster, overridden by a {@code DraftBooster=} line where the edition
     * has one. Set and collector boosters have keys of their own, so no
     * worker ever opens one.
     */
    static final String DRAFT_BOOSTER = "Draft";

    /**
     * Minimum booster size of a sealed-legal set. Matches the rule Forge
     * itself uses in {@code AdventureEventData.isValidDraftBlock()}; excludes
     * historical sets (DRK, FEM, …) whose 8-card boosters are too small to
     * yield a real sealed pool.
     */
    static final int MIN_BOOSTER_CARDS = 12;

    /** The edition types no sealed-legal set has: online sets and un-sets. */
    private static final Set<CardEdition.Type> NOT_SEALED_LEGAL_TYPES =
            EnumSet.of(CardEdition.Type.ONLINE, CardEdition.Type.FUNNY);

    /**
     * The set's draft booster template, or empty.
     *
     * <p>Read off the edition rather than {@code StaticData.getBoosters()}: that
     * map holds the same Draft templates (keyed by bare code, other booster
     * types under an affixed key), but only under each set's own code, while
     * the editions lookup also resolves a set's alias and two-letter code.
     *
     * <p>Empty rather than an exception for a set Forge does not know: the set
     * code can come from a decks file or a {@code -D} property, and an unknown
     * edition is a configuration error the caller names, not a
     * {@code NullPointerException} from inside the lookup.
     */
    static Optional<SealedTemplate> forSet(String setCode) {
        return edition(setCode).map(edition -> edition.getBoosterTemplate(DRAFT_BOOSTER));
    }

    /**
     * The codes of the sealed-legal sets, in Forge's edition order: the one
     * place the rule lives, and the list every random set is drawn from.
     *
     * <p>A sealed-legal set is one whose edition {@code Type} is neither
     * {@code ONLINE} (the Magic Online and Arena releases: the MTGO Masters
     * Editions and Remastered sets, the Alchemy sets) nor {@code FUNNY} (the
     * un-sets), and whose {@link #DRAFT_BOOSTER} template holds at least
     * {@link #MIN_BOOSTER_CARDS} cards. The {@code ONLINE} exclusion keeps out
     * digital-only cards; a digital release Forge types otherwise, such as
     * Pioneer Masters ({@code REPRINT}, Arena reprints of paper cards), is
     * sealed-legal. Kept beside
     * {@link #forSet} because both answer which booster a worker opens: every
     * set listed here is one {@code forSet} finds a template for.
     */
    static List<String> sealedLegalSets() {
        List<String> sealedLegal = new ArrayList<>();
        for (CardEdition edition : StaticData.instance().getEditions().getOrderedEditions()) {
            if (NOT_SEALED_LEGAL_TYPES.contains(edition.getType())) {
                continue;
            }
            SealedTemplate template = edition.getBoosterTemplate(DRAFT_BOOSTER);
            if (template == null) {
                continue;
            }
            if (template.getNumberOfCardsExpected() < MIN_BOOSTER_CARDS) {
                continue;
            }
            sealedLegal.add(edition.getCode());
        }
        return sealedLegal;
    }

    /**
     * The code the set's edition goes by, which an alias resolves to, or
     * {@code setCode} unchanged when Forge knows no such set.
     *
     * <p>What a corpus line records: every downstream join compares set codes
     * as strings, so a pool opened under {@code CON} and one opened under
     * {@code CFX} must not read as two sets.
     */
    static String canonicalCode(String setCode) {
        return edition(setCode).map(CardEdition::getCode).orElse(setCode);
    }

    private static Optional<CardEdition> edition(String setCode) {
        return Optional.ofNullable(StaticData.instance().getEditions().get(setCode));
    }
}
