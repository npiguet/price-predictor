# Cards

The converted card, the vocabulary it is tokenized under, and what is known of how a card has been printed. The card-text, card-name and vocabulary terms every package shares are in the root `GLOSSARY.md`; the card price and the cheapest printing are in `../price_predictor/GLOSSARY.md`.

## Language

### Card conversion

**Conversion check**:
A comparison of each converted card's converted ability text against the card's Oracle text, scored as word-bag similarity, that flags cards the converter rendered badly.
_Avoid_: oracle check, validation

**Word-bag similarity**:
The share of words two texts have in common, counted with repetition and ignoring order, after both are normalised to the same conventions.
_Avoid_: oracle similarity, match score

### Printing data

**Printing data**:
What is known about how a card has been printed rather than what it does: whether it is on the reserved list, its rarity, its printings count, its cheapest-printing year, its legalities and whether it is ABU-only. A model receives it beside the card's text, never inside it.
_Avoid_: metadata, meta, side-channel, enrichment, printing metadata

**Default printing data**:
The printing data assumed for a card that has none of its own, such as a hypothetical card.
_Avoid_: empty printing data, unknown printing data

**Printings count**:
The number of sets a card has been printed in.
_Avoid_: reprint count, printing count

**Cheapest-printing year**:
The year the set of the card's cheapest printing was released, never earlier than 1993. It is not the year the card was first printed.
_Avoid_: release year, first-printed year, print year

**ABU-only**:
True of a card whose every constructed-legal printing is in Alpha, Beta or Unlimited.
_Avoid_: is_abu, old-border-only

**Recognized format**:
One of the ten constructed formats whose legality printing data records: standard, pioneer, modern, brawl, legacy, vintage, pauper, commander, penny and oathbreaker. A card's legalities are the recognized formats it is legal in; restricted does not count as legal there.
_Avoid_: format (unqualified), supported format
