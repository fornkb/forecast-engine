"""Sign-in for the web app: the ERP provider's admin and one login per client company.

Users live in config/users.yaml next to config/clients/. Passwords are stored only as salted
PBKDF2 hashes. A signed-in browser carries a cookie signed with a server secret (HMAC), so it
cannot be forged or edited; it names the user and when it expires.

Roles:
  admin   the ERP provider's team: every client, Add client, AI settings and cost
  client  one company's own pages only (its forecast, reviews, decisions, profile)

When no users file exists yet, one admin login (admin / admin123) is created so a fresh
install can sign in; change it before anyone else can reach the app.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

COOKIE = "session"
SESSION_HOURS = 12
ITERATIONS = 200_000
DEFAULT_ADMIN = ("admin", "admin123")
USERNAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,39}$")
MIN_PASSWORD = 6
_LOCK = threading.Lock()


@dataclass(frozen=True)
class User:
    username: str
    role: str  # admin | client
    client_id: str = ""

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def may_open(self, client_id: str) -> bool:
        return self.is_admin or client_id == self.client_id


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        scheme, rounds, salt, expected = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(rounds))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), expected)


class Users:
    """The users file: read on every check (small), written under a lock."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> list[dict]:
        if not self.path.exists():
            self._write([self._entry(*DEFAULT_ADMIN, role="admin")])
        data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        return [u for u in data.get("users", []) if isinstance(u, dict) and u.get("username")]

    def _write(self, users: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# Web app logins. Passwords are salted PBKDF2 hashes, never plain text.\n"
            "# role admin = the ERP provider's team; role client = one company's own pages.\n"
        )
        body = yaml.safe_dump({"users": users}, sort_keys=False, allow_unicode=True)
        self.path.write_text(header + body, encoding="utf-8")

    @staticmethod
    def _entry(username: str, password: str, role: str, client_id: str = "") -> dict:
        entry = {"username": username, "role": role, "password": hash_password(password)}
        if client_id:
            entry["client_id"] = client_id
        return entry

    def authenticate(self, username: str, password: str) -> User | None:
        name = username.strip().lower()
        for entry in self._read():
            if entry["username"] == name and check_password(password, entry.get("password", "")):
                return User(name, entry.get("role", "client"), entry.get("client_id", ""))
        return None

    def get(self, username: str) -> User | None:
        for entry in self._read():
            if entry["username"] == username:
                return User(username, entry.get("role", "client"), entry.get("client_id", ""))
        return None

    def logins_for(self, client_id: str) -> list[str]:
        return [u["username"] for u in self._read() if u.get("client_id") == client_id]

    def validate_new(self, username: str, password: str) -> str:
        """The cleaned login name, or ValueError with a message people can act on."""
        name = username.strip().lower()
        if not USERNAME.match(name):
            raise ValueError(
                "A login name is 2 to 40 characters: lowercase letters, digits, _ . or -."
            )
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"A password needs at least {MIN_PASSWORD} characters.")
        if self.get(name) is not None:
            raise ValueError(f"The login {name!r} already exists.")
        return name

    def add(self, username: str, password: str, role: str, client_id: str = "") -> User:
        """Add a login. Raises ValueError with a message people can act on."""
        name = self.validate_new(username, password)
        if role not in ("admin", "client") or (role == "client") != bool(client_id):
            raise ValueError("A client login belongs to exactly one client.")
        with _LOCK:
            users = self._read()
            if any(u["username"] == name for u in users):
                raise ValueError(f"The login {name!r} already exists.")
            users.append(self._entry(name, password, role, client_id))
            self._write(users)
        return User(name, role, client_id)


class Sessions:
    """Signed cookies: base64(json) + "." + HMAC-SHA256 of it."""

    def __init__(self, secret_path: Path) -> None:
        self.secret = self._secret(secret_path)

    @staticmethod
    def _secret(path: Path) -> bytes:
        configured = os.environ.get("ENGINE_WEB_SECRET", "").strip()
        if configured:
            return configured.encode()
        with _LOCK:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(secrets.token_hex(32), encoding="utf-8")
            return path.read_text(encoding="utf-8").strip().encode()

    def _sign(self, body: bytes) -> str:
        return hmac.new(self.secret, body, hashlib.sha256).hexdigest()

    def issue(self, user: User) -> str:
        payload = {"u": user.username, "exp": int(time.time()) + SESSION_HOURS * 3600}
        body = base64.urlsafe_b64encode(json.dumps(payload).encode())
        return f"{body.decode()}.{self._sign(body)}"

    def read(self, cookie: str | None) -> str | None:
        """The signed-in username, or None for a missing, forged or expired cookie."""
        if not cookie or "." not in cookie:
            return None
        body, signature = cookie.rsplit(".", 1)
        if not hmac.compare_digest(self._sign(body.encode()), signature):
            return None
        try:
            payload = json.loads(base64.urlsafe_b64decode(body.encode()))
        except (ValueError, TypeError):
            return None
        if not isinstance(payload, dict) or payload.get("exp", 0) < time.time():
            return None
        return str(payload.get("u") or "") or None


def safe_next(target: str, fallback: str = "/") -> str:
    """Only a path on this site may follow a sign-in (never another site)."""
    if target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return fallback


__all__ = [
    "COOKIE",
    "MIN_PASSWORD",
    "Sessions",
    "User",
    "Users",
    "check_password",
    "hash_password",
    "safe_next",
]
