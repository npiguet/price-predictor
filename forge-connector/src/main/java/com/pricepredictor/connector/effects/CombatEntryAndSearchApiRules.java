package com.pricepredictor.connector.effects;

import com.pricepredictor.connector.effects.ApiEvents.Rule;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static com.pricepredictor.connector.effects.ApiEvents.put;

/**
 * The {@link ApiEvents} rules for entering combat, becoming blocked and
 * searching a library.
 */
final class CombatEntryAndSearchApiRules {

    private CombatEntryAndSearchApiRules() {
    }

    /**
     * Who entered combat as a clause resolved, an attacker that became
     * blocked, and a library searched.
     *
     * <p>Every API that puts a creature onto the battlefield attacking or
     * blocking ({@code Token}, {@code CopyPermanent}, {@code ChangeZoneAll},
     * {@code ChangeZone}, {@code Dig}, {@code DigUntil}, {@code Meld}, each
     * through {@code SpellAbilityEffect.addToCombat}) or makes a creature
     * block ({@code Block}) writes what {@link CombatBefore#changes} reads:
     * who joined combat and which attackers it blocked. {@code
     * ChangeCombatants} reads the same beside its reselections ({@link
     * CombatRemovalApiRules}), a permanent spell's entry beside its doors
     * ({@link PermanentStateApiRules}). {@code BecomesBlocked} blocks
     * attackers only.
     *
     * <p>Not {@code Camouflage}: its clause runs as the {@code DeclareBlocker}
     * replacement inside the declare-blockers turn action, where no effect
     * half is open (its record is that replacement's rewrite, whose incoming
     * is the declaration it replaces), and its piles are the defending
     * player's declaration, not a resolution's blocks. Not {@code SwitchBlock}: it
     * moves blockers between attackers already blocked, which stay blocked.
     *
     * <p>{@code ChangeZone} also searches libraries. Forge counts a player's
     * searches of their own library ({@code Player.incLibrarySearched}, in
     * {@code ChangeZoneEffect} alone), so a count that moved is a search,
     * which no bus event announces; written as a look at that library named
     * {@value BusEvents#SEARCHED_LIBRARY}, Forge's trigger mode for it, so a
     * search reads apart from a scry and a surveil. A search whose
     * chooser is not the library's owner is not counted by Forge: {@link
     * UncountedSearches} reads it from the clause, and its event names the
     * library's owner. A clause that both searched and put its card in
     * attacking reports the attack alone.
     */
    static void combatEntryAndSearchRules(Map<String, Rule<?>> rules) {
        put(rules, Rule.each(EventType.STATE_FLAG_CHANGE, CombatEntryAndSearchApiRules::combatBefore,
                        (sa, host, before) -> before == null ? List.of() : before.changes(host.getGame())),
                "Token", "CopyPermanent", "ChangeZoneAll", "Dig", "DigUntil", "Meld", "Block");
        put(rules, Rule.each(EventType.STATE_FLAG_CHANGE, CombatEntryAndSearchApiRules::beforeChangeZone,
                        (sa, host, before) -> changedZone(sa, host, before)),
                "ChangeZone");
        put(rules, Rule.one(EventType.BECAME_BLOCKED, CombatEntryAndSearchApiRules::combatBefore,
                        (sa, host, before) -> before == null ? Optional.empty() : before.becameBlocked(host.getGame())),
                "BecomesBlocked");
    }

    private static CombatBefore combatBefore(SpellAbility sa, Card host) {
        return CombatBefore.of(host.getGame());
    }

    /** What a zone change is read against: the combatants and every player's searches. */
    private record BeforeChangeZone(
            CombatBefore combat, Map<Player, Integer> searches, Map<Player, Integer> uncounted) {
    }

    private static BeforeChangeZone beforeChangeZone(SpellAbility sa, Card host) {
        Map<Player, Integer> searches = new LinkedHashMap<>();
        for (Player player : host.getGame().getPlayers()) {
            searches.put(player, player.getLibrarySearched());
        }
        return new BeforeChangeZone(combatBefore(sa, host), searches, UncountedSearches.before(sa, host));
    }

    private static List<EffectEvent> changedZone(SpellAbility sa, Card host, BeforeChangeZone before) {
        if (before == null) {
            return List.of();
        }
        List<EffectEvent> combat = before.combat().changes(host.getGame());
        if (!combat.isEmpty()) {
            return combat;
        }
        EffectEvent searched = new EffectEvent(EventType.CARD_LOOKED_AT)
                .param(EventParam.FROM_ZONE, CardSpelling.zoneName(ZoneType.Library))
                .param(EventParam.MODE, BusEvents.SEARCHED_LIBRARY);
        before.searches().forEach((player, count) -> {
            if (player.getLibrarySearched() > count) {
                searched.subject(Refs.of(player));
            }
        });
        UncountedSearches.happened(sa, before.uncounted()).forEach(owner -> searched.subject(Refs.of(owner)));
        return searched.subjects().isEmpty() ? List.of() : List.of(searched);
    }
}
