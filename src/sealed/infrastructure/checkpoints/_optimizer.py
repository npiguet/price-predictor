"""An optimizer's saved state, put back into the optimizer a resumed run built."""

from __future__ import annotations

from typing import Any

import torch


def restore_optimizer(
    optimizer: torch.optim.Optimizer, state: dict[str, Any] | None, device: torch.device,
) -> None:
    """Load ``state`` into ``optimizer`` and move its momentum and variance
    buffers to ``device``; a checkpoint holding no optimizer state leaves the
    optimizer as it was built."""
    if not state:
        return
    optimizer.load_state_dict(state)
    for slot in optimizer.state.values():
        for key, value in slot.items():
            if isinstance(value, torch.Tensor):
                slot[key] = value.to(device)
