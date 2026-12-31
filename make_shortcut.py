import base64
import subprocess
import sys
from pathlib import Path
from gui import build_wave_icon

BASE_DIR = Path(__file__).resolve().parent
ICON_PATH = BASE_DIR / "assistant.ico"
MAIN_SCRIPT = BASE_DIR / "main.py"

pythonw = Path(sys.executable).with_name("pythonw.exe")
if not pythonw.exists():
    pythonw = Path(sys.executable)

# 1. Генерируем .ico файл в папку проекта
icon_img = build_wave_icon(256)
icon_img.save(
    ICON_PATH,
    format="ICO",
    sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
)
print(f"1. Иконка готова: {ICON_PATH}")

# 2. Создаём ярлык и в папке проекта, и на реальном Рабочем столе Windows
ps_script = f"""
$ErrorActionPreference = "Stop"
$WshShell = New-Object -ComObject WScript.Shell
$Desktop = [Environment]::GetFolderPath('Desktop')

$Targets = @(
    (Join-Path "{BASE_DIR}" "Ассистент.lnk"),
    (Join-Path $Desktop "Ассистент.lnk")
)

foreach ($Path in $Targets) {{
    $Shortcut = $WshShell.CreateShortcut($Path)
    $Shortcut.TargetPath = "{pythonw}"
    $Shortcut.Arguments = '"{MAIN_SCRIPT}"'
    $Shortcut.WorkingDirectory = "{BASE_DIR}"
    $Shortcut.IconLocation = "{ICON_PATH},0"
    $Shortcut.Description = "Локальный голосовой ассистент"
    $Shortcut.Save()
    Write-Output "Создан ярлык: $Path"
}}
"""

# Кодируем в UTF-16LE Base64, чтобы PowerShell не ломал кириллицу
encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
res = subprocess.run(
    ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
    capture_output=True,
    text=True,
)

if res.stdout:
    print(res.stdout.strip())
if res.returncode != 0:
    print("Ошибка PowerShell:", res.stderr)
