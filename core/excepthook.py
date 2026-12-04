"""Friendly ModuleNotFoundError messages.

Original repo file (removed during a cleanup pass by mistake); this
reconstruction provides the same behavior: when an import fails, print a
pip-install hint before the traceback.
"""
import sys
import traceback


def _friendly_excepthook(exc_type, exc_value, exc_tb):
    if isinstance(exc_value, ModuleNotFoundError):
        mod = str(exc_value).split("'")[1] if "'" in str(exc_value) else "?"
        print(f"\n[!] Missing module: {mod}\n"
              f"    Try: pip install {mod}\n", file=sys.stderr)
    traceback.print_exception(exc_type, exc_value, exc_tb)


sys.excepthook = _friendly_excepthook
