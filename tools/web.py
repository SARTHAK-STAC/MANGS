"""Web browsing and search tools."""

from __future__ import annotations

import urllib.parse
import webbrowser


def open_website(url: str) -> str:
    """Open a website URL in the user's default web browser.

    Args:
        url: Website address or domain (e.g., "https://github.com" or "youtube.com").

    Returns:
        A short status message confirming the URL was opened or describing an error.
    """
    raw = url.strip()
    if not raw:
        return "Error: Please provide a URL."

    if "://" not in raw:
        normalized = f"https://{raw}"
    else:
        normalized = raw

    parsed = urllib.parse.urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return f"Error: Invalid or unsupported web URL '{url}'."

    try:
        opened = webbrowser.open(normalized, new=2)
        if opened:
            return f"Opened {normalized} in your browser."
        return f"Requested browser to open {normalized}."
    except Exception as exc:
        return f"Error opening website '{normalized}': {exc}"


def search_web(query: str) -> str:
    """Search the web for a query using the user's default web browser.

    Args:
        query: Search terms to look up (e.g., "ESP32-S3 pinout").

    Returns:
        A short status message confirming the search was launched.
    """
    cleaned = query.strip()
    if not cleaned:
        return "Error: Please provide a search query."

    encoded = urllib.parse.quote_plus(cleaned)
    search_url = f"https://www.google.com/search?q={encoded}"

    try:
        webbrowser.open(search_url, new=2)
        return f"Searching the web for '{cleaned}'."
    except Exception as exc:
        return f"Error searching the web for '{cleaned}': {exc}"
