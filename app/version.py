"""Which build of the tool is running.

The deploy workflow writes ``app/_build_info.py`` (git commit + build date)
just before uploading to the Hugging Face Space, so the live site can say
exactly which GitHub commit it is running. Local runs, where that file does
not exist, report "development build".
"""

from __future__ import annotations

try:  # generated at deploy time; never committed (see .gitignore)
    from app._build_info import BUILD_DATE, BUILD_SHA
except ImportError:  # local / test run
    BUILD_SHA, BUILD_DATE = "", ""

REPO_URL = "https://github.com/Rolleroo/decay-fingerprint-website"


def version_label() -> str:
    """Short human-readable version, e.g. 'Version 3f9e328 (2026-12-19)'."""
    if not BUILD_SHA:
        return "Version: development build"
    short = BUILD_SHA[:7]
    return f"Version {short} ({BUILD_DATE})" if BUILD_DATE else f"Version {short}"


def version_markdown() -> str:
    """Version line with the commit linked to GitHub when known."""
    if not BUILD_SHA:
        return version_label()
    short = BUILD_SHA[:7]
    date = f" ({BUILD_DATE})" if BUILD_DATE else ""
    return f"Version [{short}]({REPO_URL}/commit/{BUILD_SHA}){date}"
