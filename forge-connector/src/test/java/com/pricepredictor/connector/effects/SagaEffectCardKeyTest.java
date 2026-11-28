package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.ForgeExtension;
import forge.game.Game;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.replacement.ReplacementEffect;
import forge.game.spellability.SpellAbility;
import forge.game.trigger.Trigger;
import forge.game.trigger.WrappedAbility;
import forge.game.zone.ZoneType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * A trait on an effect card a saga chapter's ability made keys to the
 * chapter's {@code built} trigger, not to the keyword's bare key, which no
 * line of the sidecar carries.
 */
@ExtendWith(ForgeExtension.class)
class SagaEffectCardKeyTest {

    private static final String KUMANO = "cardsfolder/k/kumano_faces_kakkazan_etching_of_kumano.txt";
    private static final String URZA = "cardsfolder/u/urzas_saga.txt";
    private static final String SONG = "cardsfolder/s/song_of_freyalise.txt";

    private static Player you(Game game) {
        return game.getPlayers().get(0);
    }

    private static Trigger chapter(Card saga, int chapter) {
        for (Trigger trigger : saga.getCurrentState().getTriggers()) {
            if (trigger.getKeyword() != null && String.valueOf(chapter).equals(trigger.getParam("Chapter"))) {
                return trigger;
            }
        }
        throw new AssertionError("no chapter " + chapter + " trigger on " + saga.getName());
    }

    private static void resolveChapter(Game game, Trigger chapter) {
        WrappedAbility wrapped = new WrappedAbility(chapter, chapter.ensureAbility(), you(game));
        wrapped.setActivatingPlayer(you(game));
        TestBoard.castAndResolve(game, wrapped);
    }

    private static ProvenanceKey chapterKey(String script, int trigger) {
        return new ProvenanceKey(script, 0, TraitKind.KEYWORD, 0).withBuilt(TraitKind.TRIGGER, trigger);
    }

    @Test
    void kumanosChapterTwoEffectCardKeysItsChapter() {
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Card saga = TestBoard.onBattlefield(game, you(game), "Kumano Faces Kakkazan");
        resolveChapter(game, chapter(saga, 2));

        Card effect = game.getCardsIn(ZoneType.Command).get(0);
        Trigger spellCast = effect.getCurrentState().getTriggers().get(0);
        assertEquals(chapterKey(KUMANO, 1), ProvenanceResolver.of(spellCast), "the SpellCast trigger");

        TestBoard.castUntargeted(game, you(game), "Grizzly Bears");
        game.getStack().addAllTriggeredAbilitiesToStack();
        game.getStack().resolveStack();
        int replacements = 0;
        for (Card each : game.getCardsIn(ZoneType.Command)) {
            for (ReplacementEffect replacement : each.getCurrentState().getReplacementEffects()) {
                assertEquals(chapterKey(KUMANO, 1), ProvenanceResolver.of(replacement), "the replacement");
                replacements++;
            }
        }
        assertEquals(1, replacements, "the second effect card's replacement");
    }

    /**
     * Chapters I and II of Song of Freyalise both grant the ability, and
     * Forge leaves no back-reference from the granted ability to the chapter
     * that granted it (its state is the saga's, its host the creature), so no
     * chapter is named: the key stays the keyword's bare key and no index is
     * guessed.
     */
    @Test
    void songOfFreyalisesGrantedManaAbilityKeepsTheBareKeyWhenTwoChaptersGrantIt() {
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Card saga = TestBoard.onBattlefield(game, you(game), "Song of Freyalise");
        Card bears = TestBoard.inPlay(game, you(game), "Grizzly Bears");
        resolveChapter(game, chapter(saga, 2));

        SpellAbility mana = TestBoard.ability(bears, ApiType.Mana);

        assertEquals(new ProvenanceKey(SONG, 0, TraitKind.KEYWORD, 0), ProvenanceResolver.of(mana));
    }

    /**
     * Each of Urza's Saga's chapters I and II grants its own ability and only
     * that chapter's chain names the ability's SVar, so the granted ability
     * keys to the chapter's {@code built} trigger.
     */
    @Test
    void urzasSagaGrantedAbilitiesKeyTheChapterWhoseChainNamesThem() {
        Game game = TestBoard.startedTwoPlayerGame(PhaseType.MAIN1);
        Card saga = TestBoard.onBattlefield(game, you(game), "Urza's Saga");
        resolveChapter(game, chapter(saga, 1));
        resolveChapter(game, chapter(saga, 2));

        assertEquals(chapterKey(URZA, 0), ProvenanceResolver.of(TestBoard.ability(saga, ApiType.Mana)),
                "chapter I's mana ability");
        assertEquals(chapterKey(URZA, 1), ProvenanceResolver.of(TestBoard.ability(saga, ApiType.Token)),
                "chapter II's Construct ability");
    }
}
