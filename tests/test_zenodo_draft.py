"""The Zenodo draft script (.github/scripts/zenodo_draft.py): retries after HTTP 5xx answers and
the deposit metadata."""

import importlib.util
import io
import urllib.error
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "zenodo_draft.py"


@pytest.fixture
def zd():
    spec = importlib.util.spec_from_file_location("zenodo_draft", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _server(monkeypatch, answers):
    """Make urlopen answer with ``answers`` in turn: an HTTP code (an error) or a body (success)."""
    seen = []

    def urlopen(request, timeout=None):
        seen.append(request.get_method())
        answer = answers[len(seen) - 1]
        if isinstance(answer, int):
            fp = io.BytesIO(b'{"message": "error"}')
            raise urllib.error.HTTPError(request.full_url, answer, "error", {}, fp)
        return _Response(answer)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return seen


def test_a_5xx_answer_is_retried_with_doubling_waits(zd, monkeypatch, capsys):
    seen = _server(monkeypatch, [500, 502, b'{"id": 1}'])
    waits = []
    out = zd.call("DELETE", "https://zenodo.test/api/x", "token", sleep=waits.append)
    assert out == {"id": 1}
    assert seen == ["DELETE"] * 3
    assert waits == [zd.BACKOFF, 2 * zd.BACKOFF]
    assert "retry 1 of 4" in capsys.readouterr().out


def test_retries_stop_after_the_limit(zd, monkeypatch):
    seen = _server(monkeypatch, [503] * 10)
    waits = []
    with pytest.raises(zd.ZenodoError, match="HTTP 503"):
        zd.call("GET", "https://zenodo.test/api/x", retries=3, backoff=1.0, sleep=waits.append)
    assert len(seen) == 4
    assert waits == [1.0, 2.0, 4.0]


def test_a_4xx_answer_is_not_retried(zd, monkeypatch):
    seen = _server(monkeypatch, [400, b"{}"])
    with pytest.raises(zd.ZenodoError, match="HTTP 400"):
        zd.call("PUT", "https://zenodo.test/api/x", body={"a": 1}, sleep=lambda s: None)
    assert seen == ["PUT"]


def test_post_is_never_repeated(zd, monkeypatch):
    seen = _server(monkeypatch, [500, b"{}"])
    with pytest.raises(zd.ZenodoError, match="HTTP 500"):
        zd.call("POST", "https://zenodo.test/api/x", sleep=lambda s: None)
    assert seen == ["POST"]


def test_metadata_version_has_no_leading_v(zd):
    cff = {
        "title": "topocorr",
        "version": "0.3.0",
        "date-released": "2026-12-29",
        "authors": [{"family-names": "Mehmood", "given-names": "Kaleem"}],
    }
    md = zd.metadata(cff, "v0.3.0", "owner/topocorr")
    assert md["version"] == "0.3.0"
    assert md["publication_date"] == "2026-12-29"
    assert md["related_identifiers"][0]["identifier"].endswith("/tree/v0.3.0")
    assert zd.metadata(cff, "0.3.0", "owner/topocorr")["version"] == "0.3.0"
