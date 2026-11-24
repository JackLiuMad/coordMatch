"""硬件信息采集模块，供基准测试脚本使用。"""
from __future__ import annotations
import platform
import os
import subprocess


def collect_hardware_info() -> dict:
    info = {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_cores_logical": os.cpu_count(),
    }

    try:
        if platform.system() == "Windows":
            result = subprocess.run(
                ["powershell", "-Command",
                 "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | Format-List"],
                capture_output=True, text=True, timeout=10,
            )
            lines = result.stdout.strip().split("\n")
            for line in lines:
                line = line.strip()
                if line.startswith("Name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                elif line.startswith("NumberOfCores"):
                    info["cpu_cores_physical"] = int(line.split(":", 1)[1].strip())
                elif line.startswith("NumberOfLogicalProcessors"):
                    info["cpu_cores_logical"] = int(line.split(":", 1)[1].strip())

            result2 = subprocess.run(
                ["powershell", "-Command",
                 "Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory | Format-List"],
                capture_output=True, text=True, timeout=10,
            )
            for line in result2.stdout.strip().split("\n"):
                line = line.strip()
                if line.startswith("TotalPhysicalMemory"):
                    info["ram_gb"] = round(int(line.split(":", 1)[1].strip()) / 1024**3, 1)
        else:
            info["cpu_model"] = platform.processor() or "unknown"
            info["cpu_cores_physical"] = os.cpu_count()
    except Exception:
        info["cpu_model"] = platform.processor() or "unknown"

    return info


def format_hardware_info(info: dict | None = None) -> str:
    if info is None:
        info = collect_hardware_info()
    parts = []
    if "cpu_model" in info:
        parts.append(info["cpu_model"])
    cores = f"{info.get('cpu_cores_physical', '?')}核{info.get('cpu_cores_logical', '?')}线程"
    parts.append(cores)
    if "ram_gb" in info:
        parts.append(f"{info['ram_gb']}GB RAM")
    parts.append(info.get("os", "unknown"))
    parts.append(f"Python {info.get('python_version', '?')}")
    return ", ".join(parts)


def print_hardware_info():
    info = collect_hardware_info()
    print(f"[环境] {format_hardware_info(info)}")
    return info


if __name__ == "__main__":
    print_hardware_info()