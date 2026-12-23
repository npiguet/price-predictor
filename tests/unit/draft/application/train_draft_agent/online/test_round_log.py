"""The online-GRPO log parser reads back what the round and run reports print."""

from __future__ import annotations

from pathlib import Path

import pytest

from draft.application.train_draft_agent.online import parse_round_log
from draft.application.train_draft_agent.online._advantages import AdvantageStats
from draft.application.train_draft_agent.online._diagnostics import SweepDiagnostics
from draft.application.train_draft_agent.online._round_report import (
    RoundDiagnostics,
    format_round_lines,
)
from draft.application.train_draft_agent.online._run_report import RunOutcome, format_final_summary


def _logged(lines: list[str]) -> list[str]:
    """``lines`` as ``progress_log.log`` prints them."""
    return [f"[2026-08-08 12:00:00] {line}" for line in lines]


def _round(index: int, *, margin: float | None = 0.123) -> RoundDiagnostics:
    return RoundDiagnostics(
        learner_label="gen4", anchor_label="gen1", index=index, drafts=8,
        total_drafts=8 * (index + 1), learner_drafters=24, dropped_drafters=1,
        learner_picks=1000, gen_seconds=30.0, train_seconds=12.0,
        reward=AdvantageStats(reward_mean=-0.25, reward_std=0.5, adv_std=0.9,
                              adv_near_zero_frac=0.125, adv_large_frac=0.375,
                              adv_absmax=2.5),
        sweep=SweepDiagnostics(entropy=1.25, perplexity=2.5, off_argmax_rate=0.3,
                               mean_logp=-1.5, kl_prev_new=0.00125, kl_init_new=0.0125),
        policy_loss=-0.0123, grad_norm=1.75, lr=1e-5, anchor_margin=margin,
        label_means={"gen4": 0.5, "gen1": 0.375}, window_drafts=64,
    )


class _Window:
    """The two fields of ``AnchorWindow`` the closing block reads on a best."""

    best_margin, best_round, margin = 0.25, 1, 0.123


def test_a_round_reads_back_its_figures():
    log = parse_round_log(_logged(format_round_lines(_round(3))))
    assert log.rounds == [{
        "round": 3, "learner_drafters": 24, "r_mean": -0.25, "r_std": 0.5, "a_std": 0.9,
        "a_near0": 0.125, "a_big": 0.375, "a_max": 2.5,
        "entropy": 1.25, "ppl": 2.5, "off_argmax": 0.3,
        "mean_logpi": -1.5, "policy_loss": -0.0123, "grad_norm": 1.75,
        "kl_step": 0.00125, "kl_init": 0.0125, "lr": 1e-5,
        "margin": 0.123, "window": 64,
    }]
    assert log.best_margin is None and log.best_round is None


def test_the_closing_block_gives_the_best_margin():
    outcome = RunOutcome(rounds=2, total_drafts=16, learner_picks=2000,
                         latest_path=Path("latest.pt"), snapshot_path=None,
                         best_path=Path("best.pt"))
    lines = format_round_lines(_round(0)) + format_round_lines(_round(1))
    lines += format_final_summary(outcome, elapsed=60.0, window=_Window())
    log = parse_round_log(_logged(lines))
    assert [r["round"] for r in log.rounds] == [0, 1]
    assert (log.best_margin, log.best_round) == (0.25, 1)


def test_a_skipped_round_and_a_requoted_round_add_no_row():
    skipped = _round(1)
    skipped.skipped, skipped.skip_reason = True, "all rewards equal"
    requote = format_round_lines(_round(0, margin=0.9))
    lines = format_round_lines(_round(0)) + format_round_lines(skipped) + requote
    log = parse_round_log(_logged(lines))
    assert [(r["round"], r["margin"]) for r in log.rounds] == [(0, 0.123)]


def test_an_undefined_margin_leaves_the_progress_figures_out():
    (row,) = parse_round_log(_logged(format_round_lines(_round(0, margin=None)))).rounds
    assert "margin" not in row and "window" not in row
    assert row["kl_step"] == pytest.approx(0.00125)
