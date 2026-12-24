"""File discovery, reading, opening, and note-taking tools."""

from __future__ import annotations

import os
from pathlib import Path

import config

_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "AppData",
        "Library",
        ".cache",
    }
)


def _matches_query(path: Path, tokens: list[str]) -> bool:
    """Return True if all query tokens appear in the file name or extension."""
    name_lower = path.name.lower()
    return all(token in name_lower for token in tokens)


def find_files(query: str, search_dir: str = "", max_results: int = 10) -> str:
    """Search common user directories (or a specified directory) for matching files.

    Args:
        query: Words or filename fragments to match (e.g., "resume pdf" or "budget").
        search_dir: Optional directory path to search instead of Desktop, Documents,
            and Downloads.
        max_results: Maximum number of matching file paths to return (1 to 25).

    Returns:
        A newline-separated list of matching file paths, or a message if none matched.
    """
    cleaned = query.strip().lower()
    if not cleaned:
        return "Error: Please provide a filename or search term."

    tokens = [tok.lstrip(".") if tok in {"pdf", "txt", "docx", "xlsx", "csv", "py", "md"} else tok for tok in cleaned.split()]
    limit = max(1, min(max_results, 25))

    if search_dir.strip():
        candidate = Path(search_dir).expanduser().resolve()
        if not candidate.exists() or not candidate.is_dir():
            return f"Error: Directory '{search_dir}' does not exist."
        roots = [candidate]
    else:
        roots = [d for d in config.DEFAULT_SEARCH_DIRS if d.exists() and d.is_dir()]
        if not roots:
            roots = [Path.home()]

    matches: list[str] = []
    try:
        for root in roots:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in _SKIP_DIR_NAMES and not d.startswith(".")]
                for filename in filenames:
                    file_path = Path(dirpath) / filename
                    if _matches_query(file_path, tokens):
                        matches.append(str(file_path))
                        if len(matches) >= limit:
                            break
                if len(matches) >= limit:
                    break
            if len(matches) >= limit:
                break
    except Exception as exc:
        return f"Error searching files: {exc}"

    if not matches:
        searched = ", ".join(str(r) for r in roots)
        return f"No files matching '{query}' were found in {searched}."

    lines = [f"{idx}. {path}" for idx, path in enumerate(matches, start=1)]
    return "Found matching files:\n" + "\n".join(lines)
