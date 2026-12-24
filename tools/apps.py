"""Application launching and management tools."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import config

# Common Windows executable aliases for quick lookup
_WINDOWS_APP_ALIASES: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    "task manager": "taskmgr.exe",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "firefox": "firefox.exe",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "spotify": "spotify.exe",
    "word": "winword.exe",
    "excel": "excel.exe",
    "powerpoint": "powerpnt.exe",
    "snipping tool": "snippingtool.exe",
    "settings": "ms-settings:",
}


def _find_windows_app_path(exe_name: str) -> str | None:
    """Resolve an executable via PATH, App Paths registry, or Start Menu shortcuts."""
    direct = shutil.which(exe_name)
    if direct:
        return direct

    try:
        import winreg

        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    value, _ = winreg.QueryValueEx(key, "")
                    if value and Path(value).exists():
                        return str(value)
            except OSError:
                continue
    except ImportError:
        pass

    return None


def _find_windows_shortcut(app_name: str) -> Path | None:
    """Search Windows Start Menu folders for a matching .lnk shortcut."""
    target = app_name.lower().strip()
    start_menu_dirs = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    for root in start_menu_dirs:
        if not root.exists():
            continue
        for lnk in root.rglob("*.lnk"):
            if target in lnk.stem.lower():
                return lnk
    return None


def open_app(app_name: str) -> str:
    """Open a desktop application by name on the user's laptop.

    Args:
        app_name: Friendly name or executable name of the app (e.g., "notepad",
            "calculator", "chrome", "vscode").

    Returns:
        A short status message indicating whether the application was launched.
    """
    cleaned = app_name.strip()
    if not cleaned:
        return "Error: Please provide an application name."

    key = cleaned.lower()
    os_name = config.OS_NAME

    try:
        if os_name == "windows":
            candidate = _WINDOWS_APP_ALIASES.get(key, cleaned)
            if candidate.startswith("ms-"):
                os.startfile(candidate)  # type: ignore[attr-defined]
                return f"Opened {cleaned}."

            exe_candidates = [candidate]
            if not candidate.lower().endswith(".exe"):
                exe_candidates.append(f"{candidate}.exe")

            for exe in exe_candidates:
                resolved = _find_windows_app_path(exe)
                if resolved:
                    subprocess.Popen([resolved], shell=False)
                    return f"Opened {cleaned}."

            shortcut = _find_windows_shortcut(cleaned)
            if shortcut:
                os.startfile(str(shortcut))  # type: ignore[attr-defined]
                return f"Opened {shortcut.stem}."

            return f"Error: Could not find application '{cleaned}' on Windows."

        if os_name == "darwin":
            result = subprocess.run(
                ["open", "-a", cleaned],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                return f"Opened {cleaned}."
            return f"Error: Could not open '{cleaned}': {result.stderr.strip()}"

        # Linux / other POSIX
        resolved = shutil.which(cleaned) or shutil.which(key)
        if resolved:
            subprocess.Popen([resolved], shell=False)
            return f"Opened {cleaned}."
        return f"Error: Could not find application '{cleaned}' on {os_name}."

    except Exception as exc:
        return f"Error opening '{cleaned}': {exc}"
