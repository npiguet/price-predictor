"""The stream takes over Ctrl-C; a test gives it back."""

import signal

import pytest


@pytest.fixture(autouse=True)
def _signal_handlers():
    kept = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in kept.items():
        signal.signal(number, handler)
