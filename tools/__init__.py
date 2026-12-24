"""Tool registry for ZENO local function calling."""

from __future__ import annotations

from typing import Callable

from tools.apps import open_app
from tools.files import find_files
from tools.system import system_status
from tools.web import open_website, search_web

TOOLS: list[Callable[..., str]] = [
    open_app,
    open_website,
    search_web,
    system_status,
    find_files,
]

__all__ = [
    "TOOLS",
    "open_app",
    "open_website",
    "search_web",
    "system_status",
    "find_files",
]
