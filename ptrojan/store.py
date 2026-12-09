"""Tiny nested-JSON results store (section -> cell -> method -> record)."""
import json, os, threading

_LOCK = threading.Lock()


def record(path, section, cell, method, **rec):
    with _LOCK:
        s = {}
        if os.path.exists(path):
            try:
                s = json.load(open(path, encoding="utf-8"))
            except Exception:
                s = {}
        s.setdefault(section, {}).setdefault(cell, {}).setdefault(method, {}).update(rec)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump(s, open(path, "w", encoding="utf-8"), indent=2)
    return rec


def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
