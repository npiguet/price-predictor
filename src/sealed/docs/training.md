# Vocabulary, encoder, scorer and picker training

Rules to respect when running or changing `build-vocab`, `train-encoder`, `train-scorer` or `train-picker`. Flags and defaults are each command's `--help`; what each stage specifies is in `specs/2026-03-28-sealed-deck-picker.md`, `specs/2026-04-27-encoder-fine-tuning.md`, `specs/2026-05-03-card-winnability-pretraining.md` and `specs/2026-05-19-deck-picker.md`.

## Vocabulary and encoder

- The sealed vocabulary (`build-vocab --vocab-path`) is independent from the price-side one; building one does not modify the other. `[MASK]` is seeded for `train-encoder`'s MLM loss.
- `train-encoder` saves only the encoder weights; the label heads and the MLM head are filtered out at save time. The pool mode is recorded in the checkpoint's config.
- Its train/validation split is card-disjoint.
- A card referenced in `cards-played.txt` with no converted `.txt` is warned about and dropped. It does not block the run.
- Every `train-encoder` run overwrites its winnability-label file, `--winnability-labels-output` (by default `winnability-labels.txt` in `--model-output`).

## Scorer and picker

- `train-scorer` Phase A (the default, `--card-encoder-lr 0`) reads stored card embeddings and leaves the card encoder as it is. Phase B (`--card-encoder-lr` nonzero) fine-tunes the card encoder alongside the scorer and needs either `--scorer-checkpoint <phaseA>.pt` (fresh start, encoder from the then-required `--encoder-checkpoint` and its vocabulary from `--vocab-path`: another vocabulary gives the encoder wrong token ids with no error) or `--resume <phaseB>.pt`.
- A Phase B checkpoint carries `encoder_state_dict` and `encoder_config`, so a resumed run reads no encoder file. Its vocabulary is read from the path the checkpoint records (`training_config["vocab_path"]`), or from `--vocab-path` when given; a Phase B checkpoint that records none is refused without the flag (exit 2).
- Architecture flags configure a fresh run only. On `--resume`, `--scorer-checkpoint` or `--picker-checkpoint` they are forbidden; the architecture comes from the checkpoint.
- A run's checkpoints record the architecture of the model saved in them (the architecture entries of `training_config`), and a scorer's best file is named for it. `RunCheckpoints` (`sealed.infrastructure.checkpoints`) reads both off the model, never off the trainer's config: on a start from a checkpoint that config holds the architecture flags' defaults, not the loaded model's architecture.
- The best scorer checkpoint is selected by scorer accuracy; the best picker checkpoint by validation reward.
- `train-picker` scores each sampled deck's chosen nonland cards and nonbasic lands only, never basics. A non-zero `--kl-coef` requires `--picker-checkpoint`, the reference picker. A resumed run inherits that path from its checkpoint and reloads it, so it trains against the same reference; a KL run whose checkpoint records none is refused (exit 2). Checkpoints hold picker weights only.
