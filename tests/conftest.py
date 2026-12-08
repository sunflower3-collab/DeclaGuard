"""Tests run without an API key and without network access, so a paid call cannot happen by accident."""
import socket

import pytest


@pytest.fixture(autouse=True)
def _no_key_no_network(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def _blocked(*args, **kwargs):
        raise RuntimeError("Network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
