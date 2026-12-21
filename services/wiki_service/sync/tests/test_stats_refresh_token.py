"""The stats refresh carries its own token, in a header.

refresh-stats.php accepts the token both containers are started with
(WIKI_REFRESH_TOKEN) in the X-Refresh-Token header. The two sides are
written in different languages and share nothing but this contract, so
the caller's half is pinned here: the header's name, the token's source
and a URL that carries no parameters.
"""

from types import SimpleNamespace

import requests

from ..config import SyncConfig
from ..state_manager import StateManager
from ..sync_engine import SyncEngine


class FakeWiki:
    """Stand-in for MWClient: the refresh also purges the main page."""

    def purge_page(self, title):
        return {}


def test_the_refresh_sends_its_token_in_a_header(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(ok=True, status_code=200)

    monkeypatch.setattr(requests, "get", fake_get)
    config = SyncConfig(
        wiki_url="http://wiki:80",
        mw_user="agent",
        mw_pass="the-agent-password",
        wiki_refresh_token="the-refresh-token",
        wiki_dir=tmp_path,
        sync_state=tmp_path / "sync.json",
    )
    engine = SyncEngine(config, StateManager(config.sync_state))
    engine._mw = FakeWiki()

    engine._refresh_wiki_caches()

    ((url, kwargs),) = calls
    assert url == "http://wiki:80/refresh-stats.php"
    assert kwargs["headers"] == {"X-Refresh-Token": "the-refresh-token"}
    assert "params" not in kwargs


def test_the_token_comes_from_the_environment(monkeypatch, tmp_path):
    """The compose file hands the sync container WIKI_REFRESH_TOKEN; the
    config reads it under that name."""
    monkeypatch.setenv("WIKI_REFRESH_TOKEN", "from-the-environment")
    monkeypatch.chdir(tmp_path)
    assert SyncConfig().wiki_refresh_token == "from-the-environment"
