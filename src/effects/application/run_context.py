"""One training run's state, and how a run is built from its config.

Everything an epoch, the resume file and a checkpoint read lives in one
:class:`RunContext`, so none of them is handed the run piece by piece.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from effects.application.ability_text import known_texts
from effects.application.step_preparation import (
    PreparerSettings,
    StepPreparer,
    training_heads,
)
from effects.application.step_workers import StepWorkerPool
from effects.application.surface_batching import (
    IdentityTable,
    Materializer,
    NoiseState,
)
from effects.application.train_effect_model import (
    RunSpec,
    TrainEffectModelConfig,
    recorded_flags,
)
from effects.application.training_schedule import (
    LEARNING_RATE,
    WEIGHT_DECAY,
    ControlScoreStopper,
    Curriculum,
    warmup_steps,
)
from effects.application.weight_average import WeightAverage, average_rate
from effects.domain.ability_encoder import (
    AbilityEncoder,
    AbilityEncoderConfig,
)
from effects.domain.ability_tokenizer import TOKENIZER_RULES, TOKENIZER_RULES_KEY
from effects.domain.baselines import baseline_masks
from effects.domain.checkpoint_layout import layout_settings
from effects.domain.effect_predictor import EffectPredictor, EffectPredictorConfig
from effects.domain.input_layout import SlotKind
from effects.domain.loss_denominators import LossDenominators
from effects.domain.loss_rows import ignore_compile_notices
from effects.domain.output_layout import FieldSpec
from effects.domain.settings_shape import SETTINGS_SHAPE, SETTINGS_SHAPE_KEY
from effects.infrastructure.sidecar_io import script_vocabularies
from effects.infrastructure.vocabulary_file import vocabulary_surface

logger = logging.getLogger(__name__)


#: Learned vectors and tables the weight decay would pull toward zero though
#: they are not matrices: the relation tables (zero-initialised, so decay is
#: no neutral pull) and the real-face subtype offset.
_NO_DECAY_PARAMETERS = frozenset({"rel_k", "rel_v", "real_face_subtype_offset"})


def _decays(owner: torch.nn.Module, name: str, param: torch.Tensor) -> bool:
    """Whether weight decay reaches ``param``: only a weight matrix does, never
    a bias, a gain, a dispersion, an embedding table or a learned vector."""
    return (
        param.ndim >= 2
        and not isinstance(owner, torch.nn.Embedding)
        and name not in _NO_DECAY_PARAMETERS
    )


def _split_by_decay(module: torch.nn.Module) -> tuple[list, list]:
    """``module``'s parameters, those weight decay reaches and the rest."""
    decayed, plain = [], []
    for owner in module.modules():
        for name, param in owner.named_parameters(recurse=False):
            (decayed if _decays(owner, name, param) else plain).append(param)
    return decayed, plain


def parameter_groups(encoder, predictor, identity_table=None) -> list[dict]:
    """Per module, a group with weight decay and one without, both named for
    ``clip_per_group``, which clips the two halves as one norm.

    Clipped apart (FR-095): the predictor's gradient norm runs several times the
    encoder's, and a joint clip would shrink the encoder's update by it.
    Decay reaches the weight matrices only; an empty half is
    left out.
    """
    modules = [("encoder", encoder), ("predictor", predictor)]
    if identity_table is not None:
        modules.append(("identity", identity_table))
    groups = []
    for name, module in modules:
        decayed, plain = _split_by_decay(module)
        for params, decay in ((decayed, WEIGHT_DECAY), (plain, 0.0)):
            if params:
                groups.append({"name": name, "params": params, "weight_decay": decay})
    return groups


@dataclass
class RunContext:
    """What every step of a run trains with, and where the run has got to."""

    spec: RunSpec
    device: torch.device
    encoder_config: AbilityEncoderConfig
    predictor_config: EffectPredictorConfig
    encoder: AbilityEncoder
    predictor: EffectPredictor
    optimizer: torch.optim.Optimizer
    warmup: int
    #: The host half of the steps this process prepares, and of validation.
    preparer: StepPreparer
    #: The device halves: training's carries the noise on ``e``, scoring's none.
    training: Materializer
    scoring: Materializer
    #: Noise on every training batch's ``e`` (FR-056); never on a scoring
    #: batch.
    noise: NoiseState
    #: The identity baseline's table; None for every other variant.
    identity_table: IdentityTable | None
    #: The run's settings (``training_settings``), which every checkpoint and
    #: the resume file record and a resume compares (FR-063).
    training_settings: dict
    #: Each epoch's field set, fixed up front so tasks queued for the workers
    #: before an epoch began read the same one.
    fields: Mapping[int, tuple[FieldSpec, ...]]
    #: The best control score and the patience counted since it (FR-069).
    stopper: ControlScoreStopper
    #: The averaged weights validation, stopping and checkpoints read (research T4).
    average: WeightAverage
    #: The processes preparing the run's steps; None prepares them here.
    pool: StepWorkerPool | None = None
    #: Training steps taken over the whole run.
    step: int = 0
    #: Each shipped term's loss denominator (FR-062): the startup pre-pass's,
    #: or the resumed run's; None until either sets it.
    loss_denominators: LossDenominators | None = None

    def fix_warmup(self, warmup: int) -> None:
        """Fix the run's warmup, and the averaged weights' start it decides,
        at ``warmup``: a resume takes the one the run it continues fixed."""
        self.warmup = warmup
        self.average.start = average_start(self.spec.config, warmup)

    @property
    def best_control_score(self) -> float | None:
        """The best control score so far (FR-069), as ``resume.pt`` and every
        checkpoint record it; None before an epoch set one."""
        return self.stopper.best_score


def api_vocabularies(config: TrainEffectModelConfig) -> tuple[list[str], list[str]]:
    """The script-API head's two vocabularies; read only when the head trains,
    since the read is every sidecar of every tree."""
    if config.api_weight <= 0.0:
        return [], []
    return script_vocabularies(config.source_trees.folders())


def preparer_settings(spec: RunSpec) -> PreparerSettings:
    """What every preparer of this run is built from, here or in a worker."""
    config, facts = spec.config, spec.facts
    api_types, param_keys = api_vocabularies(config)
    if api_types:
        logger.info(
            "Script-API head over %d API types and %d parameter keys.",
            len(api_types), len(param_keys),
        )
    return PreparerSettings(
        config=config, seed=spec.seed, split=facts.split,
        rarity=facts.rarity, api_types=tuple(api_types),
        param_keys=tuple(param_keys),
        heads=training_heads(config, api_types=api_types),
        legality_mode_counts=facts.legality_mode_counts,
        rule_outputs=facts.rule_outputs,
    )


def training_settings(spec: RunSpec, *, api_types, param_keys) -> dict:
    """The run's settings, recorded once (FR-063): every checkpoint and
    ``resume.pt`` hold this dict and a resume compares it. The recorded flags
    (``recorded_flags``), the corpus, selection set (FR-069) and shard listing
    (11.4) by digest, the tokenizer files by hash, the script-API
    vocabularies, and the tokenizer rules and input layout the run trained
    under."""
    facts = spec.facts
    return {
        SETTINGS_SHAPE_KEY: SETTINGS_SHAPE,
        **recorded_flags(spec.config, seed=spec.seed),
        "corpus_digest": facts.digest,
        "selection_set_digest": facts.selection_set_digest,
        "corpus_shards_digest": facts.shards_digest,
        **spec.tokenizer_hashes,
        "api_types": list(api_types),
        "param_keys": list(param_keys),
        TOKENIZER_RULES_KEY: TOKENIZER_RULES,
        **layout_settings(),
    }


def average_start(config: TrainEffectModelConfig, warmup: int) -> int:
    """The training step the averaged weights start at under ``warmup``."""
    return Curriculum(config.curriculum_epoch).average_start(
        warmup=warmup, steps_per_epoch=config.steps_per_epoch,
    )


def epoch_fields(spec: RunSpec) -> dict[int, tuple[FieldSpec, ...]]:
    """Each epoch's field set, from the sampling classes the corpus's manifest
    counts training records of (``CorpusFacts.trained_classes``)."""
    curriculum = Curriculum(spec.config.curriculum_epoch)
    return {
        epoch: curriculum.fields_for(epoch, spec.facts.trained_classes)
        for epoch in range(1, spec.config.epochs + 1)
    }


def compile_modules(encoder: AbilityEncoder, predictor: EffectPredictor) -> None:
    """Compile the encoder and the effect predictor's trunk in place, as a
    run on the GPU does (Triton's kernels): fewer, fused launches per step,
    and results that differ from uncompiled ones by rounding alone. Their
    parameter names, and so every checkpoint, stay as they are. Shapes are
    dynamic, since a step's text groups and slot counts vary: a start
    compiles a few graphs in its first steps, a few more at its first
    scoring (evaluation mode), and reuses them after. A run on the CPU, the
    tests', stays uncompiled: Inductor's CPU code needs a C++ compiler."""
    logger.info(
        "Compiling the encoder and the effect predictor (torch.compile, dynamic shapes): "
        "the first steps and the first scoring of this start compile.")
    ignore_compile_notices()
    encoder.compile(dynamic=True)
    predictor.compile(dynamic=True)


def build_run(spec: RunSpec, preparer: StepPreparer, *, device: torch.device) -> RunContext:
    """The encoder, the predictor, the optimizer and both device halves, sized by
    ``preparer``."""
    config = spec.config
    vocab_size = preparer.tokenizer.vocab_size
    widths = preparer.surface_spec.widths
    encoder_config = AbilityEncoderConfig(
        vocab_size=vocab_size,
        e_dim=config.e_dim,
        d_model=config.encoder_d_model,
        n_layers=config.encoder_layers,
    )
    predictor_config = EffectPredictorConfig(
        global_features=widths[SlotKind.GLOBAL],
        act_features=widths[SlotKind.ACT],
        player_features=widths[SlotKind.PLAYER],
        card_features=widths[SlotKind.CARD],
        ability_features=widths[SlotKind.ABILITY],
        e_dim=config.e_dim,
        vocab_size=vocab_size,
        n_api_types=len(preparer.api_types),
        n_param_keys=len(preparer.param_keys),
        encoder_d_model=encoder_config.d_model,
        relation_values=config.relation_values,
    )
    encoder = AbilityEncoder(encoder_config).to(device)
    predictor = EffectPredictor(predictor_config).to(device)
    if device.type == "cuda":
        compile_modules(encoder, predictor)
    masks = baseline_masks(config.variant)
    # The identity baseline's table replaces the encoder's output, so the
    # optimizer has to see it.
    identity_table = (
        _new_identity_table(config, device) if masks.identity_embedding else None
    )
    noise = NoiseState(config.e_noise, config.steps_per_epoch)
    warmup = warmup_steps(epochs=config.epochs, steps_per_epoch=config.steps_per_epoch)
    average = WeightAverage(
        {"encoder": encoder, "predictor": predictor, "identity_table": identity_table},
        rate=average_rate(
            grad_accum=config.grad_accum, steps_per_epoch=config.steps_per_epoch,
            ema_epochs=config.ema_epochs,
        ),
        start=average_start(config, warmup),
    )
    logger.info(
        "Averaged weights: %.1f MB on %s, rate %.3g per optimizer step from step %d.",
        average.nbytes() / 2**20, device, average.rate, average.start,
    )
    return RunContext(
        spec=spec, device=device,
        encoder_config=encoder_config, predictor_config=predictor_config,
        encoder=encoder, predictor=predictor,
        optimizer=torch.optim.AdamW(
            parameter_groups(encoder, predictor, identity_table),
            lr=LEARNING_RATE,
        ),
        warmup=warmup,
        preparer=preparer,
        training=Materializer(device, masks, identity_table, noise=noise),
        scoring=Materializer(device, masks, identity_table),
        noise=noise,
        identity_table=identity_table,
        training_settings=training_settings(
            spec, api_types=preparer.api_types, param_keys=preparer.param_keys,
        ),
        fields=epoch_fields(spec),
        stopper=ControlScoreStopper(config.patience),
        average=average,
    )


def _new_identity_table(config: TrainEffectModelConfig, device: torch.device) -> IdentityTable:
    """The identity baseline's table, one row per text the sidecars hold."""
    texts = known_texts(
        config.source_trees.sidecar_roots(),
        vocabulary_surface(config.tokenizer_files.vocab),
    )
    logger.info("Identity table over %d ability texts.", len(texts))
    return IdentityTable(texts, config.e_dim).to(device)
