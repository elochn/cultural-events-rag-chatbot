"""Tests for the data collection (scripts/fetch_data.py). Run: python -m pytest -v

The real OpenAgenda API is never called: requests.get is replaced by a fake
that returns pages we wrote ourselves. No API key and no internet needed.
"""
import json

from scripts import fetch_data


class FakeResponse:
    """Looks like a requests response: .json() and .raise_for_status()."""
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data

    def raise_for_status(self):
        pass


def test_fetch_events_follows_pages(monkeypatch):
    # 2 fake pages: the first one gives a cursor "after", the second one does not
    pages = [{"events": [{"uid": 1}, {"uid": 2}], "after": ["cursor"]},
             {"events": [{"uid": 3}], "after": None}]
    calls = []

    def fake_get(url, headers, params, timeout):
        calls.append(dict(params))           # copy of what the script asked for
        return FakeResponse(pages[len(calls) - 1])

    monkeypatch.setattr(fetch_data.requests, "get", fake_get)
    monkeypatch.setattr(fetch_data.time, "sleep", lambda seconds: None)  # no waiting

    events = fetch_data.fetch_events("fake-key")

    assert [event["uid"] for event in events] == [1, 2, 3]   # the 2 pages are joined
    assert len(calls) == 2                                   # stops when there is no cursor
    assert calls[0]["city[]"] == "Paris"                     # Paris filter
    assert "timings[gte]" in calls[0]                        # date filter
    assert calls[1]["after[]"] == ["cursor"]                 # page 2 uses the cursor


def test_save_events_writes_json(tmp_path):
    path = tmp_path / "raw" / "events.json"          # tmp_path: a temporary folder from pytest
    fetch_data.save_events([{"uid": 1, "title": "Expo"}], path)
    assert json.loads(path.read_text(encoding="utf-8")) == [{"uid": 1, "title": "Expo"}]
