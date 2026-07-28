from __future__ import annotations

import sys

import pytest

from transfer_hub import credentials


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI test")
def test_dpapi_fallback_round_trip_does_not_store_plaintext(tmp_path, monkeypatch):
    credential_file = tmp_path / "credentials.dpapi.json"
    monkeypatch.setattr(credentials, "_CREDENTIAL_FILE", credential_file)
    secret = "test-secret-that-must-not-appear-in-the-file"

    credentials._fallback_set(credentials.YOUTUBE_CREDENTIAL, secret)

    assert credentials._fallback_get(credentials.YOUTUBE_CREDENTIAL) == secret
    assert secret not in credential_file.read_text(encoding="utf-8")


def test_save_youtube_key_returns_only_a_hint(monkeypatch):
    observed = {}

    def fake_set(name, secret):
        observed.update(name=name, secret=secret)
        return "test-store"

    monkeypatch.setattr(credentials, "_set_password", fake_set)

    result = credentials.save_youtube_key("test-api-key-1234")

    assert observed == {
        "name": credentials.YOUTUBE_CREDENTIAL,
        "secret": "test-api-key-1234",
    }
    assert result == {
        "saved": True,
        "key_hint": "••••1234",
        "storage": "test-store",
    }
    assert "test-api-key-1234" not in repr(result)


def test_save_seedream_key_returns_only_a_hint(monkeypatch):
    observed = {}

    def fake_set(name, secret):
        observed.update(name=name, secret=secret)
        return "test-store"

    monkeypatch.setattr(credentials, "_set_password", fake_set)

    result = credentials.save_seedream_key("test-ark-key-5678")

    assert observed == {
        "name": credentials.SEEDREAM_CREDENTIAL,
        "secret": "test-ark-key-5678",
    }
    assert result == {
        "saved": True,
        "key_hint": "••••5678",
        "storage": "test-store",
    }
    assert "test-ark-key-5678" not in repr(result)
