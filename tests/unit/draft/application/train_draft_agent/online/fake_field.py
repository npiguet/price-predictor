"""The field of an online run without Forge or a deck scorer."""

from __future__ import annotations

import pytest

from draft.application.train_draft_agent.online import _run
from draft.infrastructure.draft_worker import DraftWorkerLaunch
from tests.unit.draft.application.generate_draft_data.live import fake_workers
from tests.unit.draft.fake_worker import FakeDraftWorker


def fake_field(
    patch: pytest.MonkeyPatch, labeler, *workers: FakeDraftWorker,
) -> list[DraftWorkerLaunch]:
    """``labeler`` labels what ``workers`` draft; returns the launches they get."""
    patch.setattr(_run, "deck_labeler", lambda *_args: labeler)
    return fake_workers(patch, *workers)
