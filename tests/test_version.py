"""The footer version line (app/version.py)."""

import importlib

import app.version as version


def test_local_run_reports_development_build():
    importlib.reload(version)
    assert version.version_label() == "Version: development build"


def test_deployed_build_shows_short_commit_and_date(monkeypatch):
    monkeypatch.setattr(version, "BUILD_SHA", "3f9e3288045989042159c2ce65976ca31e4222a2")
    monkeypatch.setattr(version, "BUILD_DATE", "2026-12-19")
    assert version.version_label() == "Version 3f9e328 (2026-12-19)"
    md = version.version_markdown()
    assert "[3f9e328](https://github.com/Rolleroo/decay-fingerprint-website/commit/3f9e3288045989042159c2ce65976ca31e4222a2)" in md
