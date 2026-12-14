"""API keys -> users and access groups.

Keys are never stored: the key file holds only SHA-256 hashes, plus the user and groups each
key grants. Access groups come ONLY from the key, never from the request body, so a caller
can't widen their own access.

Key file (default `api_keys.json`, gitignored), a list of:
    {"key_sha256": "...", "user": "ben_carter", "groups": ["dept:sales", ...],
     "rate_per_min": 30}

Issue a key (printed once, then only its hash is kept):
    python -m es.api.auth add --user ben_carter --groups dept:sales,user:ben_carter
    python -m es.api.auth add --user admin --groups "*"
    python -m es.api.auth list
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from es.config import get_settings


@dataclass(frozen=True)
class Principal:
    user: str
    groups: tuple[str, ...]
    rate_per_min: int = 30
    key_id: str = field(default="", compare=False)  # first 8 hex chars of the hash, for logs

    @property
    def is_admin(self) -> bool:
        return "*" in self.groups


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def keys_path() -> Path:
    return get_settings().api_keys_file


def load_keys(path: Path | None = None) -> list[dict]:
    path = path or keys_path()
    if not path.exists():
        return []
    return json.loads(path.read_text())


class KeyStore:
    def __init__(self, entries: list[dict]) -> None:
        self._by_hash = {e["key_sha256"]: e for e in entries}

    def authenticate(self, key: str | None) -> Principal | None:
        if not key:
            return None
        h = hash_key(key)
        # compare_digest over every stored hash keeps timing independent of which key matched
        match = None
        for stored, entry in self._by_hash.items():
            if hmac.compare_digest(stored, h):
                match = entry
        if match is None:
            return None
        groups = tuple(g for g in match.get("groups", []) if g)
        return Principal(match["user"], groups, int(match.get("rate_per_min", 30)), h[:8])


def add_key(user: str, groups: list[str], rate: int, path: Path | None = None) -> str:
    path = path or keys_path()
    entries = load_keys(path)
    key = "esk_" + secrets.token_urlsafe(32)
    entries.append(
        {"key_sha256": hash_key(key), "user": user, "groups": groups, "rate_per_min": rate}
    )
    path.write_text(json.dumps(entries, indent=1))
    path.chmod(0o600)
    return key


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--user", required=True)
    a.add_argument("--groups", required=True, help='comma-separated, or "*" for admin')
    a.add_argument("--rate", type=int, default=30, help="requests per minute")
    sub.add_parser("list")
    args = ap.parse_args()
    if args.cmd == "add":
        key = add_key(
            args.user, [g.strip() for g in args.groups.split(",") if g.strip()], args.rate
        )
        print(f"API key for {args.user} (shown once; only its hash is stored):\n{key}")
    else:
        for e in load_keys():
            print(
                f"{e['key_sha256'][:8]}  {e['user']:20} {e.get('rate_per_min', 30):4}/min  "
                f"{','.join(e['groups'])}"
            )


if __name__ == "__main__":
    main()
