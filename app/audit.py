import hashlib
import json
import threading
from datetime import datetime, timezone
from . import config

_lock = threading.Lock()
GENESIS = "0" * 64


def _digest(prev, body):
    return hashlib.sha256((prev + json.dumps(body, sort_keys=True, default=str)).encode()).hexdigest()


def _last_hash():
    if not config.AUDIT_FILE.exists():
        return GENESIS
    lines = config.AUDIT_FILE.read_text().splitlines()
    return json.loads(lines[-1])["hash"] if lines else GENESIS


def log(event, **fields):
    try:
        with _lock:
            prev = _last_hash()
            body = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "event": event, **fields, "prev": prev}
            rec = {**body, "hash": _digest(prev, body)}
            with open(config.AUDIT_FILE, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
    except Exception as e:      # logging must never break the app
        print("audit: could not write log entry:", e)


def read(limit=500):
    if not config.AUDIT_FILE.exists():
        return []
    out = []
    for line in config.AUDIT_FILE.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out[::-1][:limit]


def verify():
    """Returns (ok, first_bad_line_number). Any edit or deletion of a past entry breaks the chain."""
    if not config.AUDIT_FILE.exists():
        return True, None
    prev = GENESIS
    for n, line in enumerate(config.AUDIT_FILE.read_text().splitlines(), 1):
        try:
            rec = json.loads(line)
            h = rec.pop("hash")
            if rec.get("prev") != prev or _digest(prev, rec) != h:
                return False, n
            prev = h
        except Exception:
            return False, n
    return True, None
