# The card embeddings

Rules to respect when running or changing `encode-cards`, or anything that reads stored card embeddings it writes. Flags and defaults are each command's `--help`; the encoder stages are specified in `specs/2026-04-27-encoder-fine-tuning.md` and `specs/2026-05-03-card-winnability-pretraining.md`.

## The card embeddings fix every downstream width

- `encode-cards` strips the `name:` line from each card and writes a `.npz` for every `.txt` under `--cards-path`, beside it, or with `--card-embeddings-path DIR` at the card's place in a tree of the same layout under `DIR` (a `cache` run directory under the layout): a `float32` array `(pooled_dim + FEATURE_COUNT,)` under the key `"embedding"`, the pooled card vector followed by the deterministic features, always in the trailing `FEATURE_COUNT` slots.
- `pooled_dim` depends on the encoder: `2·d_model` for the price encoder and for the sealed encoder's dual pool, `d_model` for the sealed encoder's attention-only pool.
- The scorer's input width is not a flag. It is the width of stored card embeddings, and the picker's input width is the scorer's. So any encoder (price or sealed, any `--d-model` or `--pool-mode`) works as long as `encode-cards` was run with it.
- A scorer checkpoint, Phase B encoder or picker whose width disagrees with the card embeddings fails fast with a clear error rather than a torch shape mismatch.
- Every reader of the card embeddings (`build-decks`, `pick-decks`, `train-scorer`, `train-picker`, `playtest-scorer`, and the draft commands) takes `--card-embeddings-path` to read them from where `encode-cards` wrote it, through `ConvertedCards(card_embeddings_path=...)` (`sealed.infrastructure.card_files`), which alone holds the beside-the-cards default; unset, it reads beside the cards.
- `encode-cards --clean` deletes every `.npz` under the tree it writes (`--card-embeddings-path`, else `--cards-path`). That is why the effect model's ability cache is never put in a converted card tree.
- `--encoder-checkpoint` and `--scorer-checkpoint` are mutually exclusive on `encode-cards`; the second extracts the encoder from a Phase B scorer checkpoint.
