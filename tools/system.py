"""System monitoring and hardware control tools."""

from __future__ import annotations

import psutil

import config


def system_status() -> str:
    """Report the laptop's current CPU, memory, disk usage, and battery status.

    Returns:
        A concise summary of CPU load, RAM usage, main disk usage, and battery state.
    """
    try:
        cpu_percent = psutil.cpu_percent(interval=0.4)
        mem = psutil.virtual_memory()

        disk_root = "C:\\" if config.OS_NAME == "windows" else "/"
        disk = psutil.disk_usage(disk_root)

        battery = psutil.sensors_battery()
        if battery is None:
            battery_text = "no battery on AC power"
        else:
            plug_state = "and charging" if battery.power_plugged else "on battery"
            battery_text = f"battery {battery.percent:.0f} percent {plug_state}"

        return (
            f"CPU {cpu_percent:.0f} percent, "
            f"RAM {mem.percent:.0f} percent, "
            f"disk {disk.percent:.0f} percent, "
            f"{battery_text}."
        )
    except Exception as exc:
        return f"Error reading system status: {exc}"
