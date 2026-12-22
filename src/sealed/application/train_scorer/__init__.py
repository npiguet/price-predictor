"""Training the deck scorer on the match-outcomes corpus: Phase A on stored
card embeddings, Phase B fine-tuning the card encoder with it.

Hides what a run starts from (a fresh scorer, a Phase A checkpoint, a resumed
run), the training examples, the pairwise loss, the encoder's forward pass in
chunks, the epoch loop and its early stop, and the checkpoints it writes.
"""

from sealed.application.train_scorer._run import TrainScorerConfig, train_scorer

__all__ = ["TrainScorerConfig", "train_scorer"]
