"""Shared torch training primitives: the device, masked policy distributions, gradient clipping.

The shared home for the small torch helpers every policy-gradient trainer in the
repository needs: ``sealed``'s picker and scorer, ``draft``'s agent, RL and online
GRPO.

The masked helpers all share one subtlety worth stating once: at masked positions
the log-probability is ``-inf`` and the probability is ``0``, so the ``p · logp``
product is ``0 · -inf = NaN``. ``torch.where`` would hide the NaN from the forward
value but autograd still backpropagates NaN through the discarded branch. Every
helper below therefore zeroes the ``-inf`` terms *before* the product, keeping both
the value and the gradient finite (the contribution is genuinely 0 there).
"""

from __future__ import annotations

import torch

__all__ = [
    "clip_per_group",
    "kl_divergence",
    "masked_log_softmax",
    "policy_entropy",
    "select_device",
]


def select_device() -> torch.device:
    """The GPU when there is one, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log-softmax over the ``True`` positions of ``mask``; ``-inf`` elsewhere."""
    return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


def policy_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row entropy of the masked softmax, shape ``(B,)``. NaN-gradient-guarded."""
    logp = masked_log_softmax(logits, mask)
    p = logp.exp()
    safe_logp = logp.masked_fill(~mask, 0.0)
    return -(p * safe_logp).sum(dim=-1)


def kl_divergence(
    logits: torch.Tensor, ref_logits: torch.Tensor, mask: torch.Tensor,
) -> torch.Tensor:
    """Per-row ``KL(π ‖ π_ref)`` over the masked positions, shape ``(B,)``.

    Same ``0 · -inf`` trap as :func:`policy_entropy`: at masked positions the
    log-ratio is ``-inf - -inf = NaN``, so it is zeroed before weighting by ``p``
    (which is 0 there anyway). Callers wanting a scalar penalty take ``.mean()``.
    """
    logp = masked_log_softmax(logits, mask)
    logq = masked_log_softmax(ref_logits, mask)
    p = logp.exp()
    log_ratio = (logp - logq).masked_fill(~mask, 0.0)
    return (p * log_ratio).sum(dim=-1)


def _clip_sets(optimizer: torch.optim.Optimizer) -> list[tuple[str, list]]:
    """The parameters each clip covers: a named group's, joined with every
    other group of its name; an unnamed group stands alone."""
    joined: dict[str, list] = {}
    sets: list[tuple[str, list]] = []
    for group in optimizer.param_groups:
        name = group.get("name")
        if name is None:
            sets.append(("group", list(group["params"])))
        elif name in joined:
            joined[name].extend(group["params"])
        else:
            joined[name] = list(group["params"])
            sets.append((name, joined[name]))
    return sets


def clip_per_group(
    optimizer: torch.optim.Optimizer, *, max_norm: float, read: bool = True,
) -> dict[str, float] | dict[str, torch.Tensor]:
    """Clip each parameter group at ``max_norm``; return the **pre-clip** L2 norms.

    Keyed by each group's ``"name"`` (``"group"`` when unnamed). Groups that
    share a name are clipped as one: a module split over two groups (one with
    weight decay, one without) keeps one norm. The pre-clip
    values are the diagnostic signal — post-clip norms are bounded by ``max_norm``
    and carry no shape information.

    ``read=False`` returns the norms as device tensors instead of floats. Reading
    one back is a device synchronization, and a caller that logs the norms only
    occasionally would otherwise stall every step for numbers it discards — the
    CPU then cannot prepare the next batch while the GPU finishes this one.
    """
    norms: dict = {}
    for name, params in _clip_sets(optimizer):
        pre_clip = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        norms[name] = float(pre_clip) if read else pre_clip.detach()
    return norms
