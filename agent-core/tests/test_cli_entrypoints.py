from __future__ import annotations

import io
import sys

from main import configure_stdio


class ReconfigurableStream(io.StringIO):
    def __init__(self):
        super().__init__()
        self.reconfigured = None

    def reconfigure(self, **kwargs):
        self.reconfigured = kwargs


def test_configure_stdio_sets_utf8_with_replacement(monkeypatch):
    stdout = ReconfigurableStream()
    stderr = ReconfigurableStream()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    configure_stdio()

    assert stdout.reconfigured == {"encoding": "utf-8", "errors": "replace"}
    assert stderr.reconfigured == {"encoding": "utf-8", "errors": "replace"}
