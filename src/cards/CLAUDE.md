# `cards` — what every package reads cards through

The converted card format, the tokenizer and the vocabulary. It imports no other package of ours, and loads no torch. The terms this file uses are defined in `GLOSSARY.md` beside it or in the root `GLOSSARY.md`. The commands that produce these files are `convert`, `check-convert` and `vocabulary` of `python -m price_predictor`: `src/price_predictor/CLAUDE.md`.

```
domain/
  converted_card/          a converted card's text by face and line, the Card parsed from it, the mana it produces
  mana_cost.py             the five colours (WUBRG), a mana cost parsed from Forge or brace notation
  card_taxonomy.py         the card types, supertypes, layouts and rarities the code recognises
  printing_data.py         what MTGJSON says of a card's cheapest printing, and the recognized formats
  tokenizer.py             a converted card as token ids under a vocabulary; the token form of keywords
application/
  build_vocabulary.py      build a vocabulary from a converted-card corpus
  conversion_check.py      word-bag similarity of each converted card against its card script's Oracle text
infrastructure/
  converted_card_files.py  read a converted tree from disk into Cards
  vocabulary_file.py       vocab.txt: write it, load a tokenizer from it
  card_filenames.py        card name → file name
```

`tests/unit/cards/test_boundaries.py` holds each entry's interface.

## Rules

- A two-faced converted card separates its faces with an `ALTERNATE` line. `Card` takes its header fields from the front face only and its ability lines from every face.
- Printing data never enters a card's text or its tokens: a model receives it beside them.
- `sanitize_card_name` and the Java `CardFilenames` give a card the same file name; a change to one is made to both, or converted cards are written where no reader looks.
- The order of the tuples in `card_taxonomy` fixes the columns of the sklearn model's features: reordering one breaks every saved model.
