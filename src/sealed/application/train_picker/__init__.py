"""Training the deck picker by REINFORCE against the training scorer.

Hides how the pools are prepared and split, the sampling of decks, the picker
reward and its baseline, the losses, the entropy schedule, the validation and
the auditor scorer's audit, what a run starts from and its reference picker,
and the epoch loop and its early stop.
"""

from sealed.application.train_picker._run import TrainPickerConfig, train_picker

__all__ = ["TrainPickerConfig", "train_picker"]
