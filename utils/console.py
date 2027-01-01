from config import settings
import sys
import traceback

RESET = "\033[0m"


def _print(text: str, color: str, file=None):
    if settings.DEBUG == True:
        print(f"  {color}{text}{RESET}", file=file)


# Color: Gray (debug / normal logs)
def log(text: str):
    if settings.DEBUG == "True":
        _print(text, "\033[90m")


# Color: Red (errors)
def error(text: str):
    _print(f"[ERROR] {text}", "\033[91m", file=sys.stderr)
    if settings.DEBUG == "True":  # bool hai toh: if settings.DEBUG
        traceback.print_exc()


# Color: Green (success)
def success(text: str):
    _print(f"[SUCCESS] {text}", "\033[92m")


# Color: Yellow (warnings)
def warning(text: str):
    _print(f"[WARNING] {text}", "\033[93m")


# Color: Blue (general info)
def info(text: str):
    _print(f"[INFO] {text}", "\033[94m")


# Color: Magenta (important steps, jaise "Starting server")
def step(text: str):
    _print(f"[STEP] {text}", "\033[95m")


# Color: Cyan (API requests / responses)
def api(text: str):
    _print(f"[API] {text}", "\033[96m")


# Color: Bold White on Red background (critical errors)
def critical(text: str):
    _print(f"[CRITICAL] {text}", "\033[1;97;41m", file=sys.stderr)
