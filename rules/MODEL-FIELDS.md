# What the gen-3 effect model reads and predicts

Reference for the heads pass (`rules/heads/`), compiled from the code at the gen-3 input layout.
A rule is learnable only when the model **reads** every fact that decides it and an output is
**trained on** the outcome. Where the spec and the code differ, this file states the code.

Sources (`src/effects/domain/`): inputs in `surface_builder.py`, `input_layout.py` (`[GLOBAL]`,
`[ACT]`, player), `card_features.py` (card), `slot_lines.py` (ability), `slot_relations.py` and
`relation_types.py` (relations), `input_vocabularies.py` (the name lists); the links themselves are
written by `forge-connector/.../effects/SnapshotLinks.java`. Outputs in `output_layout.py`,
`effect_targets.py`, `legality_targets.py`, `cost_targets.py`, `aux_head_targets.py`. Record
content in `state_snapshot.py`, `records.py`, `event_schema.py`; refusals in `record_quality.py`.

## Inputs: the token surface

One record becomes a sequence of slots: `[GLOBAL] [ACT] [PLAYER]… [CARD] [ABILITY]… [CARD] …`.
The trunk attends over all of them, and reads the relations (below) inside attention. Amounts are
raw plus signed log1p; "thermometer" is 40 bits, bit k set when the value is at least k.

| slot | features |
|---|---|
| `[GLOBAL]` | turn number; stack size; phase one-hot (untap, upkeep, draw, main1, begin_combat, declare_attackers, declare_blockers, first_strike_damage, combat_damage, end_combat, main2, end_of_turn, cleanup); combat-damage substep (first_strike, regular); whether the acting player is the active player; whether the acting player holds priority; number of emblems; day, night or neither; **the pending event** (rewrite and trigger records only; a rewrite's pending event is its incoming event): its event type one-hot over all 81 event types, its amount (`amount`, else `delta` signed by its mode), its mode one-hot over every Forge `TriggerType` and `ReplacementType` name (180), whether it is combat damage, its from-zone and to-zone one-hots; record kind (resolution, rewrite, continuous, combat, trigger, playability); moment (activation = cost half, resolution = effect half); playability subkind (decision, attackers, blockers) |
| `[ACT]` | the acting line's `e` vector (resolution: the resolving line; trigger: the trigger line; continuous: the static; rewrite: the replacement; decision: the candidate's line). A permanent spell's resolution acts through Forge's implicit cast, which has no line: `[ACT]` reads a zero `e`, and the permanent is read through its own card slot on the stack (the acting source). Scalars: X announced and whether there is one; number of modes, targets (as cast) and resolution-time choices (counts only, not their content); on a resolution's effect half, the dice rolled (count, sum, highest) and coin flips won and lost. All zero on combat records and on attackers and blockers records. The resolution outcome is **not** an input |
| player, one per player | life (scalar and thermometer); hand, library and graveyard sizes; poison; energy; this turn: creatures died under their control, spells cast, lands played; land plays the turn allows, and a flag for unlimited; floating mana per colour (W U B R G C); untapped mana production per colour; speed; rad counters; city's blessing; monarch; initiative; turn counts: cards drawn, life gained, life lost, damage taken, permanents put into their graveyard from the battlefield this turn, spells cast last turn, dungeons completed and times descended (both whole-game); whether the pending event names them as subject, as defender, as cause; is the acting player; is not the acting player; is the active player; holds priority; is a target of the acting ability (as cast) |
| card, one per entity (see "Which cards get a slot") | **characteristics**: card types multi-hot (artifact, battle, creature, enchantment, instant, land, planeswalker, sorcery, kindred, emblem); supertypes (basic, legendary, snow, world); colours; mana value; P/T split as base (after layer 7b setting effects), temporary boosts and counters, with a present flag; is a copy; is a token. **Subtypes**: one learned embedding per subtype (all 565 of Forge's `TypeLists.txt`) summed into the slot. **Face state** one-hot (front, back, flipped, melded, face_down). **Real face** of a face-down card: types, colours, mana value, printed P/T, number of subtypes, and its subtypes through the subtype table marked by a learned offset (zeros on any other card). **Mana cost**: present flag, a scalar per symbol kind (generic, W U B R G C, the ten hybrid pairs, 2/W…2/G, C/W…C/G, S, X, W/P…G/P) and one for the rest. **Printed loyalty and defense**, each scalar plus thermometer. **Status**: zone one-hot (battlefield, stack, hand, graveyard, library, exile, command); tapped; summoning sick (only on a permanent on the battlefield); damage marked; attacking; blocking; became blocked; number of blockers. **Role** one-hot (tier, library_card, exiled_with, mutate_component, last_known). **Keyword flags**: one bit per kept keyword (85: see below), read from the keyword list, the keyword lines in force and keyword counters. **Hidden keywords**, three bits: can't block, can't attack, must be blocked (lure). **Relation to the act and turn**: controlled by the acting player; targeted by the acting ability itself (as cast); is the acting ability's source; controller is the active player; controller holds priority; owner is the acting player; owner differs from controller. **Designations** multi-hot (bestowed, cloaked, commander, foretold, goaded, harnessed, manifested, monstrous, phased_out, plotted, renowned, ring_bearer, saddled, solved, specialized, suspected, unearthed, warped) plus a count of others. **X paid** for the spell it is or was cast as. **Chosen values**: chosen colours (multi-hot), a chosen card type (multi-hot), chosen creature types (rows of the subtype table), a chosen number, whether a player was chosen, how many cards and names were chosen, direction (left, right), even or odd, whether a sector and whether a mode were chosen (presence only), stored die results (count, sum). **Costs paid**: was cast, mana spent per colour, zone cast from, whether some mana carried a rider (all zero for the acting source on an effect half). **History this turn**: entered, attacked, blocked, activated a loyalty ability. **Order rank** in its zone (battlefield by timestamp, stack and library from the top, graveyard, hand and exile in Forge's zone order). **Stack extras**: number of targets, sum of divided amounts, sum of "up to" counts. **Pending event**: there is one; this card is its subject (or the subject's last-known copy); its source; its defender; among its blockers; its cause. **Command-zone object**: duration (end_of_turn, until_leaves, permanent) and the amount left on a counting-down prevention shield. **Named counters**: each named counter type but keyword counters is a learned row (232 types plus other) scaled by its count. Thermometers of total power, total toughness and toughness minus damage |
| ability, after each card | one slot per line the card carries now, from Forge's live trait lists: spell, activated, triggered, static, replacement and keyword lines, printed or granted, in force or not. Each reads its line's `e` and five flags: **active** (in force: face up, static's condition holds, Class level reached, Room door unlocked; a dungeon's current room), **granted** (not printed on the card: a static's, an attachment's, an effect's, an emblem's, a keyword counter's, a splice's), **granted by an effect** (a resolved effect's grant, an emblem's or a command-zone object's line), **cast with** (flag and count: on the keyword line the spell was cast through, an alternative-cost keyword such as flashback or evoke, with multikicker's count; or on the keyword line of a paid optional cost Forge maps to a keyword: bargain, buyback, entwine, kicker, gift, retrace, jump-start, offering, teamwork. An optional cost with no keyword, such as blight or collect evidence, sets none), **chosen** (on a charm's mode slot, the modes chosen). A charm's modes follow its root as extra slots; a Saga's chapters and a dungeon's rooms are one slot each. A keyword line with no script key (a keyword a resolved effect granted, a keyword counter's keyword) reads the keyword's reminder text filled with its values; a keyword a static grants reads the granting static's line. During training, every entity's lines but the acting source's lose their slot with the context-dropout probability |
| command-zone card, one per floating effect or pending delayed trigger the snapshot lists no entity for (`F<timestamp>`, `D<id>`) | a face-up card in the command zone, controlled by the controller of the card that made it; its ability slots are the source lines that created it, flagged granted by an effect; its duration and shield left (card part above); its `affects`, `created_by` and `pending_on` relations. It gets **no per-entity target** |

**Which cards get a slot.** Every snapshot entity but a library card below the top: every
permanent (phased-out ones too); every card in the command zone (emblems, effect cards `E<id>`,
dungeons), each with its lines; every stack object; both players' hands and graveyards; every
entity a ref names, in any zone; each library's top card (order rank 0); the cards exiled with a
permanent (role `exiled_with`); a mutated permanent's components (`mutate_component`); the pending
event's subject as it last existed (`L<id>`, `last_known`, linked to its card); a target gone since
cast (`L<id>`). A library card below the top is in the snapshot only because the record's events
draw, mill or search for it, and gets **no slot and no target**: its player's counts and library
events carry it. The top card keeps its slot and target even when the record's events move it. An ability (not a
spell) on the stack has no card slot of its own: it is its line on its host card, marked by the
host's `source_of` relation and its own `targets_i` and `triggered_by` relations.

**Kept keyword flags** (85): affinity, ascend, assist, awaken, bands_with_other, blitz, cascade,
companion, convoke, cumulative_upkeep, cycling, deathtouch, decayed, defender, delve, devoid,
disguise, disturb, doctor's_companion, double_agenda, double_strike, embalm, emerge, enchant, epic,
escape, eternalize, fading, first_strike, flanking, flash, flashback, flying, foretell, freerunning,
gift, haste, hexproof, hidden_agenda, horsemanship, improvise, indestructible, infect, jump-start,
kicker, landwalk, level_up, lifelink, madness, megamorph, menace, modular, morph, multikicker,
mutate, offering, offspring, partner, persist, phasing, protection (every quality folded), rampage,
reach, read_ahead, reconfigure, retrace, shadow, skulk, soulbond, space_sculptor, splice,
split_second, spree, start_your_engines, starting_intensity, sunburst, suspend, tiered, toxic,
trample, typecycling, unearth, vigilance, warp, wither. Every other keyword (ward, shroud, fear,
intimidate, banding, annihilator …) is read only through its line's text.

### Relations

A relation is a typed, directed link between two slots, read in attention; each family is a
forward and a reverse type, and `targets` has one type per target index 0, 1, 2 and one for 3+.
A link to an object with no slot is dropped; a line end with no slot reads its card.

| family | from → to | what sets it |
|---|---|---|
| `line_of` | ability slot → its card | reader: every ability slot |
| `line_of_the_same_card` | ability ↔ ability | reader: every pair of one card's ability slots |
| `mode_of` | charm mode slot → its root | reader |
| `merged_with` | component card → mutated permanent; melded partner → melded permanent | `getMergedCards`, `getMeldedWith` |
| `attached_to` | Aura/Equipment/Fortification → permanent or player | `getAttachedTo`, `getPlayerAttachedTo` |
| `attacks` | attacker → player, planeswalker or battle it attacks | the running combat (a removed defender's placeholder is dropped) |
| `blocks` | blocker → each attacker it blocks | the running combat |
| `in_band_with` | attacker ↔ attacker of one band | `Combat.getAttackingBands` |
| `must_block` | creature → attacker it must block | `getMustBlockCards` |
| `goaded_by` | creature → goading player | `getGoaded` |
| `targets_0`…`targets_3` | stack object's line (a spell: its card) → each of its targets; `[ACT]` → each target the acting item targets itself, as cast | each stack object's targets; the acting ability's as cast |
| `source_of` | host card → its ability's line on the stack; the acting source → `[ACT]` | stack objects and the acting ability |
| `triggered_by` | triggered ability's line → each triggering card or player | `getTriggeringObjects` |
| `affects` | a static's line → each permanent and player it applies to; an `F` floating effect → each card it applies to | Forge's static-effect lists (not written on a continuous record's board, whose answer it is) |
| `created_by` | effect card, emblem, `F` effect, `D` delayed trigger → the line (else card) that made it | `getEffectSource`, the layer rows, the delayed trigger's host |
| `pending_on` | `D` delayed trigger → each object it holds | the delayed trigger's remembered objects |
| `linked_by_text` | the line (else card) that exiled, imprinted or exiled-until-leaves → that card; a permanent → objects it lastingly remembers | `getExiledWith`, `getImprintedCards`, `getUntilLeavesBattlefield`, `getRemembered` (only while no ability of the card is on the stack) |
| `bound_to` | ciphered or haunting card → the permanent it acts through | `getEncodingCard`, `getHaunting` |
| `controls` | player → every card they control | controller (library cards: their owner) |
| `owns` | player → every card they own | `getOwner` |
| `control_granted_by` | stolen card → the card granting control | `getGainControlTargets` |
| `copy_of` | copy → the object it copies | `getCopiedPermanent`, clone origin |
| `paired_with` | soulbond pair | `getPairedWith` |
| `protects` | player → the battle they protect | `getProtectingPlayer` |
| `chose` | card → the card or player it chose, the gift's promised player | `getChosenCards`, `getChosenPlayer`, `getPromisedGift` |
| `damaged_this_turn` | source → each card or player it damaged this turn | damage history |
| `fought_this_turn` | blocker → each attacker it blocked this turn | `getBlockedThisTurn`, `getBlockedByThisTurn` |
| `crewed_by` | vehicle or mount → each creature that crewed or saddled it this turn | `getCrewedByThisTurn`, `getSaddledByThisTurn` |
| `has_the_same_name` | card ↔ card of the same name, both on the battlefield, stack or in a hand; a card that chose a name → each card of that name in any zone | reader (no face-down card; never a last-known copy and its own card) |
| `in_dungeon` | dungeon → its owner | the player's dungeon |
| `last_known_state_of` | `L<id>` copy → its card | the pending event's subject, a target gone since cast |

### In the snapshot but not read by the model

- A card's **name**: only through `has_the_same_name` (no name embedding). Face index, the copy
  source's id (only the bit and `copy_of`), the token script id (only the bit).
- **Same name** between cards in graveyards, libraries or exile (only a chooser's names reach them).
- Forge's **hidden keywords** other than can't block, can't attack and must be blocked (the
  "doesn't untap during your next untap step" kind).
- What a chosen **mode** or **sector** was (presence only); the content of the resolution-time
  `choices` and the mode names (counts only; a charm's chosen modes are its mode slots' flag).
- A stack object's divided amounts and "up to" counts per target (only their sums).
- Pending-event parameters beyond type, amount, mode, combat bit, zones, subject, source,
  defender, blockers and cause (damage type, counter type, …).
- An `F` floating effect's remembered objects (a `D` trigger's are `pending_on`).
- `this_turn` counts other than the three listed; inclusion tiers; `targets` after the
  illegal-target check (the model reads targets as cast).
- The damage-assignment choices of a combat record (left out by design: they show who has first
  strike), and its payload's `attackers` and `blocks` (read from the snapshot's combat instead).
- A library card below the top (in the snapshot only when the record's events draw, mill or search for it).

### Not in the snapshot at all

- The order and contents of a library below its top card; exiled cards nothing links or refers to.
- Counters on a player other than poison, energy and rad (a player's experience or ticket counters).
- What a permanent's cost history was beyond the mana spent, the zone cast from, X and the
  alternative or kicker line (creatures devoured or exploited, cards delved, creatures convoked).
- History beyond the listed counts and bits: spells cast this turn by type, permanents that left
  the battlefield other than to a graveyard (revolt), cards that left a graveyard, counters put
  this turn, what happened last turn other than the spells cast, a creature dealt damage by which
  source other than through `damaged_this_turn`.
- Extra turns, phases and skips still pending, except where a floating effect or delayed trigger
  the collector lists holds them; the number of times a player was tempted by the Ring.
- Restrictions or riders on floating mana.
- A text-changing effect's new words: a line reads the `e` of its key's printed text.
- The `X` a token was created with (`x_paid` is a cast's X only).
- Anything about a player's decision policy (what the AI chose to do).

## Outputs: what is trained

Supervising classes: `effect` = a resolution's effect half; `cost` = its cost half; `rewrite`,
`combat`, `continuous`, `trigger`; `decision` = a playability decision; `legality` = an attackers or
blockers record. A field trains where a record writes it; it also takes its **silent** value (zero,
"stayed", "none") on an affected entity of a record whose class gives silence, else it is absent.
A cost half never gives silence. Per-entity fields train only where the entity was affected (the
affected-only fields), except the legality fields.

### Per-entity head (one vector per card slot and player slot)

`affected` (index 0, the affected output): whether any event of the record names the entity. Trained on every slotted
entity of effect, rewrite, combat, continuous and trigger records (a trigger record's entities are
all negatives); never on playability records or cost halves, nor on a rewrite whose incoming
event is unknown. Command-zone `F`/`D` cards and library cards below the top have no target.

Card fields (any card slot: permanent, stack object, card in another zone):

| output | meaning and source | silent value on |
|---|---|---|
| `zone_outcome` | categorical: stayed, died (destroyed, sacrificed, to graveyard), exiled, to_hand, library_top, library_bottom (a move into a library by its recorded position), face_changed (any face change, transform included), phased_out, blinked (onto the battlefield after leaving it in the same record), countered, entered (onto the battlefield otherwise: a permanent spell resolving, a reanimation, a land put onto the battlefield), shuffled_into_library, to_command, ceased_to_exist (a token or copy leaving the zones), phased_in. A move into a library with neither position nor shuffle, or to the stack or another zone, is unknown. Cost halves write died, exiled, to_hand for what they sacrificed, discarded, exiled, returned | stayed: effect, rewrite, combat |
| `tap_state` | 1 tapped, 0 untapped (`tapped`/`untapped`; cost halves' tapped/untapped; the declared attacker of an anchored attackers record) | none |
| `damage_taken` | count: damage marked (minus damage healed); damage dealt as -1/-1 counters goes to the counter ladder | 0: effect, rewrite, combat |
| `power_delta`, `toughness_delta` | signed: `pt_change` deltas; a continuous contribution's boost | 0: effect, rewrite, combat, continuous |
| `pt_duration` | instant, end_of_turn, permanent; unknown when the entity's P/T changes last different times | none |
| `counters_changed` | binary: the permanent's counters changed (some type's added minus removed is not zero), cost halves included | 0: effect, rewrite, combat |
| `counters_delta` | signed: counters added minus counters removed, all types together; trained only where `counters_changed` is 1 | none |
| `counters_split` | split: how the total's counters divide among the counter types below and `other` (a softmax); trained only where `counters_changed` is 1 | none |
| `types_gained`, `types_lost` | multi-binary over the ten card types (a card type lost takes its subtypes) | 0: effect, rewrite, combat, continuous |
| `subtypes_gained`, `subtypes_lost` | multi-binary over Forge's 565 subtypes | 0: effect, rewrite, combat, continuous |
| `supertypes_gained`, `supertypes_lost` | multi-binary: basic, legendary, snow, world | 0: effect, rewrite, combat, continuous |
| `colors_gained`, `colors_lost` | multi-binary W U B R G C | 0: effect, rewrite, combat, continuous |
| `type_color_duration` | instant, end_of_turn, permanent for the type and colour changes together | none |
| `keywords_gained`, `keywords_lost` | multi-binary over 203 keywords: the 27 overlay keywords (first_strike … annihilator, `unblockable` among them), then every keyword of Forge's `Keyword` enum. Hidden-keyword changes reach none | 0: effect, rewrite, combat, continuous |
| `control_change` | binary: control changed (event, or a continuous contribution's controller) | 0: effect, rewrite, combat |
| `attached_to_change` | binary: attached or unattached | 0: effect, rewrite, combat |
| `base_power_delta`, `base_toughness_delta` | signed: a P/T-setting effect's new base minus the snapshot's base (`pt_change.set_pt`, a continuous `set_pt`) | none |
| `abilities_gained` | count of non-keyword abilities gained (an animation's granted traits, a static's grants) | 0: continuous only |
| `abilities_lost` | binary: lost abilities | 0: continuous only |
| `text_changed` | binary: a text-changing effect | 0: effect, rewrite, combat |
| `copied` | binary: the permanent became a copy (placed on the Clone entering) | 0: effect, rewrite, combat |
| `spell_copies` | count of copies made of this spell (placed on the targeted stack object, else the cause) | 0: effect, rewrite, combat |
| `targets_changed` | binary: this spell's targets changed (placed likewise) | 0: effect, rewrite, combat |
| `designations_gained`, `designations_lost` | multi-binary over the two designations a record writes a change of: **goaded** (goad's `restriction_change`) and **phased_out** (phasing). The other 16 input designations have no output column: no event records their change | none |
| `class_levels_gained` | count of Class levels gained | 0: effect only |
| `door_unlocked` | binary: a Room door unlocked | none |
| `paired` | binary: soulbond pairing | 0: effect only |
| `merged` | binary: merged into a mutated permanent | 0: effect only |
| `protector_changed` | binary; **never trained**: no source writes it | none |
| `face_after` | front, back, flipped, melded, face_down: the face after a face change, or the face a spell enters with from the stack | none |
| `removed_from_combat` | binary | 0: effect, rewrite, combat |
| `became_blocked` | binary: an attacker became blocked by an effect (`Block`, a creature put onto the battlefield blocking) | none |
| `entered_in_combat` | binary: put onto the battlefield attacking or blocking, or added to combat | none |
| `regenerated` | binary: a regeneration shield used | 0: effect, rewrite, combat |
| `damage_prevented` | count of damage prevented (cards and players) | 0: effect, rewrite, combat |

Player fields:

| output | meaning and source | silent value on |
|---|---|---|
| `life_delta` | signed: life gained or lost (a cost half's life paid) | 0: effect, rewrite, combat |
| `cards_drawn`, `cards_discarded`, `cards_milled` | counts | 0: effect, rewrite, combat |
| `library_events` | multi-binary: scry, surveil, tutor (a library search), reveal (from a library), reorder, shuffle | 0: effect, rewrite, combat |
| `poison_delta` | signed | 0: effect, rewrite, combat |
| `mana_changed` | binary: the mana pool changed (some colour's mana produced minus mana lost is not zero) | 0: effect, rewrite, combat |
| `mana_delta` | signed: mana produced minus mana lost, all colours together; trained only where `mana_changed` is 1 | none |
| `mana_split` | split: how the total's units divide among W U B R G C (a softmax); trained only where `mana_changed` is 1 | none |
| `became_monarch` | binary | 0: effect, rewrite, combat |
| `took_initiative` | binary | 0: effect, rewrite, combat |
| `gained_city_blessing` | binary | 0: effect only |
| `ventured` | binary: ventured into a dungeon (placed on the cause's controller) | 0: effect, rewrite, combat |
| `completed_dungeon` | binary | 0: effect only |
| `speed_gained` | count | 0: effect, rewrite, combat |
| `rad_delta` | signed: rad counters | 0: effect, rewrite, combat |
| `energy_delta` | signed | 0: effect, rewrite, combat |

Counter-type readings `counters_delta_<type>` (card scope only; a player's counters reach only
`poison_delta`, `energy_delta`, `rad_delta`): m1m1 p1p1 loyalty acorn acquired_taste aegis age aim
arrow arrowhead awakening bait blaze blessing blight blood bloodline bloodstain bore bounty brain
bribery brick burden cage carrion charge chorus coin collection component conqueror contested
corpse corruption croak credit crystal cube currency death defense delay depletion descent despair
devotion discovery divinity doom dream duty echo egg elixir ember eon eruption exposure eyeball
eyestalk everything fade fate feather feeding fellowship fetch filibuster film finality fire flame
flood foreshadow fungus funk fury fuse gem ghostform glyph gold growth harmony hatching hatchling
healing hit hone hope hoofprint hour hourglass hunger husk ice impostor incarnation incubation
ingredient infection influence ingenuity intel intervention invasion invitation isolation javelin
judgment ki kick knowledge landmark level loot lore luck manabond m0m1 m0m2 m1m0 m2m1 m2m2 magnet
mana manifestation mannequin matrix memory midway mine mining mire music muster necrodermis net
nest odor oil omen ore page pain palliation paralyzation petal petrification pin plague plot
pressure phylactery phyresis plan point polyp possession prey promotion pupa p0p1 p0p2 p1p0 p1p2
p2p0 p2p2 quest rally refine rejection release reprieve rev revival ribbon ritual rope rust saurian
scream scroll shell shield shred silver skewer sleep slumber sleight slime soul soot spite spore
stash storage story strife study stun supply takeover task theft tide time tower training trap
treasure unity unlock valor velocity verse vitality vortex voyage wage winch wind wish wreck
contract energy experience poison rad ticket, and `other` (keyword counters such as a flying
counter, and any unlisted type): no field of their own, each read off `counters_changed`,
`counters_delta` and `counters_split`, the type's expected signed change; a heads line may
name them. Mana-colour readings `mana_delta_<colour>`
(`mana_delta_w`, `mana_delta_u`, `mana_delta_b`, `mana_delta_r`, `mana_delta_g`,
`mana_delta_c`): no field of their own, each read off `mana_changed`, `mana_delta` and
`mana_split`, the colour's expected signed change; a heads line may name them.

### Legality fields (per entity, affected or not, no silent value)

| output | supervised on |
|---|---|
| `target_legal` | decision records whose candidate has a targeting clause: every card and player, 1 in the candidate's legal targets (the union over its clauses), 0 otherwise |
| `attacker_legal` | attackers records: 1 each legal attacker, 0 each forbidden one |
| `blocker_legal` | blockers records: 1 each legal blocker, 0 each forbidden one |
| `min_blockers` | blockers records, at the anchored attacker: the fewest blockers it needs |
| `attack_target_legal` | anchored attackers records: every player, planeswalker and battle, 1 where the anchor may attack it |
| `combat_requirement` | anchored attackers records: the anchor must attack; blockers records: each listed creature must block the anchor (509.1c) |

### Verdict head, at `[ACT]` (one row per record)

| output | supervised on |
|---|---|
| `can_play`, `affordable`, `has_legal_target` | decision records (rules-level verdict of the candidate) |
| `timing` | decision records: the play's timing allows it now |
| `failed_checks` | decision records, one binary member per check: split_second, casting_speed, whose_turn, phase, combat, activation_limit, land_play_limit, script_condition, zone, static_prohibition, cost, script_restriction |
| `cost_adjustment` | decision records that cast a card's first spell from outside the battlefield, face up: per mana symbol kind (the 34 of the mana-cost input), charged cost minus printed cost |
| `mana_paid` | cost halves: mana paid per colour W U B R G C |
| `resolution_outcome` | effect halves: resolved, fizzled, partially_fizzled, declined (no countered class: a countered item writes no effect half) |
| `effects_created` | effect halves: count of continuous effects (emblems included) and delayed triggers created |
| `replacement_result` | rewrite records: replaced, not_replaced, prevented, updated, skipped |
| `trigger_fired` | trigger records: whether the trigger fired on its pending event (about half negatives) |

### Global and created-objects heads, at `[GLOBAL]`

Both supervised on effect halves, a rewrite that edited its event in place and a rewrite holding
its set-aside ability's run.

- `turn_structure_change`: counts extra_turns, turns_skipped, extra_phases, phases_skipped (an
  event's count times each player it names).
- `day_night_change`: became_day, became_night, unchanged.
- `created_objects`: up to four groups of created objects, then an overflow flag. Each group:
  present, scripted (has a token script), count, power, toughness, how many subtypes, how many
  keywords, counters per type (P1P1, M1M1,
  LOYALTY, CHARGE, TIME, STUN, SHIELD, OIL, POISON, EXPERIENCE, KI, LEVEL, LORE, DEFENSE, other),
  controlled by a player other than the actor, kind (token, or effect object: an emblem or a
  delayed trigger; a record's delayed triggers are one group), card types, then a split of its
  subtypes over the 565 and one of its keywords over the 203 (a softmax each, read back as that
  many of the largest shares). No name. A slot no group fills
  trains its present flag alone. A token group trains power and toughness only when it is a
  creature or a Vehicle, and its types, subtypes, keywords, power and toughness only when its
  event carries characteristics (whether it is scripted, too, when the event names no token
  script); controller and counters only where the event names them; a split only where the
  group has at least one of its list. Its loss has one term per list (present, scripted, count,
  power, toughness, subtype count, keyword count, counters, other controller, kind, types,
  subtypes, keywords), each summed over its columns and the four slots, and one for the overflow
  flag.

The value, script-API and MLM heads are training-only text heads on `e`; they read no board and
are no heads-line output.

### What records carry and no output is trained on

- **Refused records** (`build-corpus`, no stratum holds them): `game-end`, a record holding a
  `player_lost` or `player_won` event or whose own life or poison changes reach 0 life or 10
  poison (D13: the game's end is a game-playing agent's to learn; `game_drawn` derives nothing
  either); `no-ability` (a resolution with no acting key); `event-flood` (more than 64 events);
  `unjoinable-key`; `no-acting-text` (a resolution whose acting keys all map to no line, except a
  permanent spell's implicit cast, which is kept).
- **Turn-based actions**: `turn_action` records (draw, cleanup discard, untap, untap-step phasing,
  day/night, lore counter) are collected but kept out of every stratum; no input kind and no output
  reads them. A turn-based action's change is learned only where another record shows it.
- **Event types with no output** (their subjects still set the affected target): `ability_activated`,
  `ability_countered`, `attackers_declared`, `blockers_declared`, `choice_made`, `clash_resolved`,
  `coin_flipped`, `combat_ended`, `dice_rolled`, `game_drawn`, `ownership_change`,
  `piles_made`, `player_lost`, `player_removed`, `player_won`, `replacement_applied`, `ring_tempts`,
  `spell_cast`, `trigger_fired`, `turn_ended`, `turn_order_reversed`, `vote_taken`, `x_changed`;
  also `name_change`, `mana_cost_change`, a hidden-keyword `keyword_change`, a `card_revealed` from
  a hand or other non-library zone, a `restriction_change` for detain or must-block (only goad
  reaches an output), and a `state_flag_change` that only names a pending trigger's mode.
- **Sources of change**: the damage-dealt event's source, which object made a token, which line
  prevented or regenerated: outputs say what happened to an entity, not from what.
- **Rewrite records**: `replaced_by` is not trained; a rewrite whose incoming event is unknown
  trains neither the affected output nor the outgoing event.
- **Trigger records**: their events are what caused them and derive no per-entity target. A
  trigger record is written only for a trigger Forge evaluates: one outside its zones, outside its
  phase or removed by a static such as Humility writes no record, so no negative; a trigger a static
  such as Torpor Orb disables does write one.
- **Never emitted**: `game_restarted` is declared in `event_schema.py`, but the connector has no
  such event type and nothing writes it.
- **Playability**: `responsible_static`, `required_elsewhere` and the other reasons a creature is
  forbidden; each targeting clause's legal targets apart (only their union); the adjusted cost of
  an activated ability, a land play, an alternative cost or a face not up.
- **Cost halves**: `revealed`, `exerted`, `convoked`, `delved`; a counter cost other than a
  removal the source can pay or a loyalty addition (left unknown); the cast card's move to the
  stack.
- **Resolution**: `conditions_met`; the random results (inputs, not outputs).
- **Continuous contributions**: `hidden_keywords`, a name change.
- **A card made outside the game** (`card_made`): no kept record carries one, since
  `build-corpus` drops every card whose script uses `MakeCard`, its one writer.
- **Fields with no writer**: `protector_changed` (Forge publishes nothing).
- **Designation changes other than goad and phasing**: monstrous, renowned, suspected, saddled,
  ring_bearer, solved and the rest are read as inputs, but no event writes their change and no
  output column holds it.
- **No silent value**, so trained only where written: `door_unlocked`, `became_blocked`,
  `entered_in_combat`, `face_after`, `base_*_delta`, `designations_*`, both durations, `tap_state`.
- **Outside the closed lists**: a subtype or keyword gained or lost that the 565-subtype or
  203-keyword list lacks; a created group's counters of a type outside its 14.
- **Player counters** other than poison, energy and rad.

## Gen-3 plan items and what was built

Status per id of `rules/GEN3-FIELDS.md`. "Where" names the code: `cf` = `card_features.py`, `il` =
`input_layout.py`, `sl` = `slot_lines.py`, `sb` = `surface_builder.py`, `sr` = `slot_relations.py`
plus `SnapshotLinks.java`, `ol` = `output_layout.py`, `et` = `effect_targets.py`, `lt` =
`legality_targets.py`, `at` = `aux_head_targets.py`.

### Inputs

| id | status | where and how |
|---|---|---|
| `in.chosen_values` | built | `cf` chosen part: colours, card type, number, player (bit plus `chose` relation), cards (count plus `chose`), names (count plus `has_the_same_name`), direction, even/odd, sector and mode (presence), stored rolls (count, sum); creature types as subtype-table rows; a modal spell's chosen modes as the `chosen` line flag |
| `in.line_flags` | built | `sl.ability_features`: active, granted, granted by an effect, cast with (flag, count), chosen |
| `in.history` | built | player turn counts (8) in `il`; card bits entered, attacked, blocked, loyalty activated in `cf`; `damaged_this_turn` (from the source), `fought_this_turn`, `crewed_by` relations |
| `in.subtypes` | built | subtype embedding over Forge's 565 subtypes (`Slot.subtypes`) |
| `in.order_rank` | built | `cf` order_rank: present flag plus scalar; none in the command zone |
| `in.designations` | built | `cf` designations multi-hot (18 plus other); `goaded_by` relation |
| `in.face_state` | built | `cf` face_state one-hot and real_face part; real-face subtypes with a learned offset; a face not up gives inactive ability slots |
| `in.floating_effects` | built | `sb.command_zone_entities`: `F`/`D` card slots reading their source lines; effect cards are snapshot entities; `cf` command_zone part (duration, shield left); `affects`, `created_by`, `pending_on` |
| `in.mana_cost` | built | `cf` mana_cost: 34 symbol kinds plus other (hybrid Phyrexian falls in other) |
| `in.library_cards` | built differently | only each library's top card gets a slot (order rank 0), also when the events name it; library cards below the top that the events name are in the snapshot but get no slot and no target (`sb.has_card_slot`) |
| `in.copy_of` | built | `cf` is-a-copy bit; `copy_of` relation |
| `in.rel_exiled_with` | built differently | family `linked_by_text` (exiled with, imprinted, exiled until it leaves, lasting remembered), from the line where Forge keeps it; cipher and haunt as `bound_to`; exiled cards as `exiled_with` slots |
| `in.rel_same_name` | built differently | `has_the_same_name` only between cards on the battlefield, stack or in a hand; a chooser's names reach any zone; none for face-down cards or a last-known copy and its card |
| `in.rel_attacks` | built | `attacks` relation |
| `in.rel_attached_to` | built | `attached_to` relation (to cards and players); the gen-2 attached flag is gone |
| `in.costs_paid` | built | `cf` costs_paid: was cast, mana per colour, cast-from zone, rider bit; zero for the acting source on an effect half |
| `in.dungeon` | built | dungeon card slot in the command zone, one ability slot per room, the current room active (`sb._slot_lines`); `in_dungeon` relation |
| `in.pending_event_details` | built | `[GLOBAL]` type, amount, mode (over all 180 Forge trigger and replacement modes), combat, from/to zone; card subject, source, defender, blockers, cause bits; player subject, defender, cause bits; last-known subject slot with `last_known_state_of` |
| `in.day_night` | built | `[GLOBAL]` day/night/neither |
| `in.rel_merged_with` | built | `merged_with` (mutate components as slots; melded partner too) |
| `in.is_token` | built | `cf` bit (token script id present; every token has one) |
| `in.rel_targets` | built | `targets_0`…`targets_3` from every stack object and from `[ACT]` |
| `in.random_results` | built | `[ACT]`: dice count, sum, highest; coins won, lost (effect halves) |
| `in.rel_protector` | built | `protects` (player to battle) |
| `in.x_paid` | built differently | `cf` x_paid: the X of a cast only; a token's creation X is not recorded |
| `in.speed` | built | player slot |
| `in.rel_paired_with` | built | `paired_with` |
| `in.printed_loyalty_defense` | built | `cf` printed_loyalty_defense |
| `in.initiative` | built | player slot bit; the Undercity is an `in.dungeon` slot |
| `in.rel_source` | built | `source_of` (host card to its stack ability's line; acting source to `[ACT]`) |
| `in.radiation` | built | player slot |
| `in.monarch` | built | player slot |
| `in.city_blessing` | built | player slot |

### Outputs

| id | status | where and how |
|---|---|---|
| `out.copies` | built | `copied` (permanent) and `spell_copies` (stack object), placed by `et._RecordPass._copies` since Forge names no subject |
| `out.designations_changed` | built differently | `designations_gained`/`_lost` over goaded and phased_out only, the two designations a record writes a change of; `class_levels_gained`, `door_unlocked`, `paired`, `merged` built; `protector_changed` exists and is never written |
| `out.face_after` | built | `face_after` from `face_change.to_state` or a spell entering from the stack |
| `out.cost_adjustment` | built | verdict `cost_adjustment`, decision records casting a card's first spell only (`at.cost_adjustment`) |
| `out.player_state_change` | built | `became_monarch`, `took_initiative`, `gained_city_blessing`, `ventured`, `completed_dungeon`, `speed_gained` |
| `out.combat_status_change` | built | `removed_from_combat`, `became_blocked`, `entered_in_combat` (one binary for entered attacking or blocking) |
| `out.subtypes_changed` | built differently | `subtypes_gained`/`_lost` over all 565 Forge subtypes (not a corpus list); `supertypes_gained`/`_lost` |
| `out.abilities_changed` | built | `abilities_gained` (count), `abilities_lost`, `text_changed` |
| `out.resolution_outcome` | built differently | verdict `resolution_outcome` on effect halves (not cost halves), no countered class; the `[ACT]` input flag is removed |
| `out.turn_structure_change` | built | global head |
| `out.day_night_change` | built | global head |
| `out.base_pt_delta` | built | `base_power_delta`, `base_toughness_delta` (no silent value) |
| `out.effects_created` | built | verdict `effects_created` (effect halves) |
| `out.targets_changed` | built | `targets_changed` on the stack object |
| `out.replacement_result` | built | verdict `replacement_result` (rewrite records) |
| `out.attack_target_legal` | built | `attack_target_legal` (`lt`) |
| `out.attack_block_requirement` | built | `combat_requirement` (`lt`) |
| `out.damage_prevented` | built | `damage_prevented` (cards and players) |
| `out.regenerated` | built | `regenerated` |
| `out.rad_delta` | built | `rad_delta` |
| `out.energy_delta` | built | `energy_delta` |

### Extensions

| id | status | where and how |
|---|---|---|
| `ext.zone_outcome` | built differently | entered, shuffled_into_library, to_command, ceased_to_exist, phased_in added; library_bottom set from the move's library position; but a library card below the top gets no target, so only the top card and exiled-with slots gain targets |
| `ext.library_events` | built | `shuffle` added; scry, surveil, tutor from the look-at's mode |
| `ext.created_objects` | built | other-controller bit, subtypes (565), counters over 14 types plus other, kind token/effect (an emblem is an effect group) |
| `ext.counter_types` | built differently | keyword counters read as granted keyword lines and keyword flags; other named counters as learned counter-table rows scaled by the count, not a scalar column each; a signed-delta output per named counter |
| `ext.keywords` | built differently | input as planned (effect-granted keywords are reminder-text lines flagged granted by an effect); output list is 203 keywords from Forge, not a corpus list |

### Planned in the gen-3 design record

| id | status | where and how |
|---|---|---|
| `planned.every_line` | built | `sl.slot_lines`: every live line, statics, triggers and replacements, granted and inactive ones, spliced lines, emblems' lines (emblem card slots); a text-changed line still reads its printed text |
| `planned.timing` | built | verdict `timing` |
| `planned.failed_checks` | built | verdict `failed_checks`, 12 members |
| `planned.owner` | built differently | no owner id on the slot: bits owner-is-acting-player and owner-differs-from-controller, plus the `owns` relation from each player |
| `planned.active_player` | built | player is-active bit; card controller-is-active bit |
| `planned.block_pairing` | built | `blocks` relation |
| `planned.priority_holder` | built | player holds-priority bit; card controller-holds-priority bit |

### Collection and curation fixes

| id | status | where and how |
|---|---|---|
| `fix.permanent_spell_resolution` | built | `record_quality.is_permanent_spell` keeps the record; `[ACT]` reads a zero `e`, the permanent is read through its card slot |
| `fix.turn_based_actions` | built differently | collected as `turn_action` records, but `build-corpus` writes them to no stratum and no input or output reads them: not trained |
| `fix.attackers_anchor` | built | attackers records carry an anchor, `legal_defenders`, `must_attack`, `tapped_by_attack` (`lt._attackers_legality`) |
