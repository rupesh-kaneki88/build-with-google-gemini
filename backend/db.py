"""Relational SQLite store with optional Google Cloud Firestore REST v1 sync."""

from __future__ import annotations

import asyncio
from contextlib import closing
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Optional
import urllib.error
import urllib.parse
import urllib.request
import uuid
from zoneinfo import ZoneInfo

from backend.config import BudgetCaps, CoordinatorProfile, Settings

logger = logging.getLogger(__name__)


def _now_ist(tz_name: str = "Asia/Kolkata") -> str:
    return datetime.now(ZoneInfo(tz_name)).replace(microsecond=0).isoformat()


def _to_firestore_value(val: Any) -> dict[str, Any]:
    if val is None:
        return {"nullValue": None}
    if isinstance(val, bool):
        return {"booleanValue": val}
    if isinstance(val, int):
        return {"integerValue": str(val)}
    if isinstance(val, float):
        return {"doubleValue": val}
    if isinstance(val, str):
        return {"stringValue": val}
    if isinstance(val, list):
        return {"arrayValue": {"values": [_to_firestore_value(v) for v in val]}}
    if isinstance(val, dict):
        return {
            "mapValue": {
                "fields": {str(k): _to_firestore_value(v) for k, v in val.items()}
            }
        }
    return {"stringValue": str(val)}


def _from_firestore_value(raw: dict[str, Any]) -> Any:
    if "nullValue" in raw:
        return None
    if "booleanValue" in raw:
        return bool(raw["booleanValue"])
    if "integerValue" in raw:
        return int(raw["integerValue"])
    if "doubleValue" in raw:
        return float(raw["doubleValue"])
    if "stringValue" in raw:
        return str(raw["stringValue"])
    if "timestampValue" in raw:
        return str(raw["timestampValue"])
    if "arrayValue" in raw:
        values = raw["arrayValue"].get("values") or []
        return [_from_firestore_value(v) for v in values]
    if "mapValue" in raw:
        fields = raw["mapValue"].get("fields") or {}
        return {k: _from_firestore_value(v) for k, v in fields.items()}
    return None


class _FirestoreRestClient:
    """Zero-dependency Cloud Firestore REST v1 client authenticated via GCP ADC."""

    def __init__(self, project_id: str, database: str = "(default)") -> None:
        self.project_id = project_id
        self.database = database
        self.base_db_url = (
            f"https://firestore.googleapis.com/v1/projects/{urllib.parse.quote(project_id)}"
            f"/databases/{urllib.parse.quote(database)}"
        )
        self.docs_url = f"{self.base_db_url}/documents"
        self._auth_lock = threading.Lock()
        self._creds: Any = None
        self._default_proj: Optional[str] = None

    def _headers(self) -> dict[str, str]:
        import google.auth
        from google.auth.transport.requests import Request as AuthRequest

        with self._auth_lock:
            if self._creds is None:
                self._creds, self._default_proj = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
            if not getattr(self._creds, "valid", False) or not getattr(self._creds, "token", None):
                self._creds.refresh(AuthRequest())
            token = self._creds.token
            proj = self.project_id or self._default_proj
        return {
            "Authorization": f"Bearer {token}",
            "X-Goog-User-Project": proj,
            "Content-Type": "application/json",
        }

    def check_ready(self, *, timeout: float = 4.0) -> tuple[bool, str]:
        req = urllib.request.Request(self.base_db_url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return True, "Cloud Firestore active (mirrored with SQLite)"
                return False, f"Cloud Firestore check returned HTTP {resp.status}; using SQLite."
        except urllib.error.HTTPError as exc:
            if exc.code == 403:
                return (
                    False,
                    "SQLite active — enable Cloud Firestore API in Google Cloud Console to mirror to cloud.",
                )
            if exc.code == 404:
                return (
                    False,
                    "SQLite active — create '(default)' Firestore database in Google Cloud Console to mirror to cloud.",
                )
            return False, f"SQLite active (Firestore HTTP {exc.code})."
        except Exception as exc:  # noqa: BLE001
            return False, f"SQLite active (Firestore unreachable: {type(exc).__name__})."

    def get_document(self, collection: str, doc_id: str, *, timeout: float = 4.0) -> Optional[dict[str, Any]]:
        path = f"{self.docs_url}/{urllib.parse.quote(collection)}/{urllib.parse.quote(doc_id)}"
        req = urllib.request.Request(path, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            fields = payload.get("fields") or {}
            return {k: _from_firestore_value(v) for k, v in fields.items()}
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def upsert_document(
        self, collection: str, doc_id: str, data: dict[str, Any], *, timeout: float = 4.0
    ) -> None:
        path = f"{self.docs_url}/{urllib.parse.quote(collection)}/{urllib.parse.quote(doc_id)}"
        body = json.dumps(
            {"fields": {str(k): _to_firestore_value(v) for k, v in data.items()}}
        ).encode("utf-8")
        req = urllib.request.Request(path, data=body, headers=self._headers(), method="PATCH")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()

    def list_documents(self, collection: str, *, timeout: float = 4.0):
        token = None
        while True:
            query = {"pageSize": 200}
            if token:
                query["pageToken"] = token
            url = f"{self.docs_url}/{urllib.parse.quote(collection)}?{urllib.parse.urlencode(query)}"
            req = urllib.request.Request(url, headers=self._headers(), method="GET")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.load(resp)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return
                raise
            for doc in payload.get("documents", []):
                if doc.get("name"):
                    doc_id = str(doc["name"]).rsplit("/", 1)[-1]
                    yield doc_id, {key: _from_firestore_value(val) for key, val in doc.get("fields", {}).items()}
            token = payload.get("nextPageToken")
            if not token:
                return

    def list_document_ids(self, collection: str) -> set[str]:
        return {doc_id for doc_id, _ in self.list_documents(collection)}

    def delete_document(self, collection: str, doc_id: str, *, timeout: float = 4.0) -> None:
        path = f"{self.docs_url}/{urllib.parse.quote(collection)}/{urllib.parse.quote(doc_id)}"
        req = urllib.request.Request(path, headers=self._headers(), method="DELETE")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise


class SilkyDatabase:
    """Thread-safe SQLite database with optional Cloud Firestore mirroring."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = Path(settings.db_path)
        self._lock = threading.RLock()
        self._firestore: Optional[_FirestoreRestClient] = (
            _FirestoreRestClient(settings.gcp_project_id, settings.firestore_database)
            if (settings.firestore_enabled and settings.gcp_project_id)
            else None
        )
        self._firestore_active = False
        self._status_detail = "SQLite database active"
        self._synced_session_hashes: dict[str, str] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._last_mirror_task: Optional[asyncio.Task[None]] = None
        self._init_schema()

    def _schedule_bg(self, fn: Callable[[], None]) -> bool:
        """Schedule a synchronous Firestore mirror write off the request path if an event loop is running."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        previous = self._last_mirror_task

        async def write_in_order() -> None:
            if previous is not None:
                await asyncio.gather(previous, return_exceptions=True)
            await asyncio.to_thread(fn)

        task = loop.create_task(write_in_order())
        self._last_mirror_task = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return True

    async def close(self) -> None:
        """Drain any pending background Firestore writes before shutdown."""
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            self._bg_tasks.clear()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS office_config (
                    id TEXT PRIMARY KEY,
                    office_configured INTEGER NOT NULL DEFAULT 0,
                    office_name TEXT NOT NULL DEFAULT '',
                    office_location TEXT NOT NULL,
                    default_delivery_location TEXT NOT NULL,
                    contact_phone TEXT NOT NULL DEFAULT '',
                    approver_name TEXT NOT NULL,
                    cab_inr INTEGER NOT NULL,
                    meal_inr INTEGER NOT NULL,
                    per_head_inr INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS expenses (
                    order_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    category TEXT NOT NULL,
                    vendor TEXT NOT NULL,
                    amount_inr INTEGER NOT NULL,
                    gst_status TEXT NOT NULL,
                    approved_by TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_memories (
                    memory_key TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    value TEXT NOT NULL,
                    reward_score REAL NOT NULL DEFAULT 0.5,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    source TEXT NOT NULL DEFAULT 'conversation',
                    last_used_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    speaker TEXT NOT NULL,
                    channel TEXT NOT NULL DEFAULT 'text',
                    text TEXT NOT NULL,
                    state TEXT NOT NULL,
                    quote_version INTEGER NOT NULL DEFAULT 0,
                    latency_ms INTEGER,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_conversation_turns_session_seq
                ON conversation_turns (session_id, seq);
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(office_config)").fetchall()}
            if "office_configured" not in cols:
                conn.execute(
                    "ALTER TABLE office_config ADD COLUMN office_configured INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(
                "UPDATE agent_memories SET reward_score = ROUND(MIN(1.0, reward_score / 10.0), 2) WHERE reward_score > 1.0"
            )
            conn.commit()

    def status_info(self) -> dict[str, Any]:
        return {
            "mode": "firestore+sqlite" if self._firestore_active else "sqlite",
            "primary": "Cloud Firestore + SQLite" if self._firestore_active else "SQLite",
            "sqlite_path": self.db_path.name,
            "firestore_enabled": self._firestore is not None,
            "firestore_active": self._firestore_active,
            "status_detail": self._status_detail,
        }

    def initialize_sync(
        self,
        *,
        legacy_ledger_path: Path,
        legacy_sessions_path: Path,
    ) -> None:
        """Migrate legacy JSON files once on startup, probe Firestore, and hydrate office settings."""
        with self._lock, closing(self._connect()) as conn:
            # 1. Migrate expenses.json if DB expenses table is empty.
            exp_count = conn.execute("SELECT COUNT(*) FROM expenses").fetchone()[0]
            if exp_count == 0 and legacy_ledger_path.exists():
                raw = legacy_ledger_path.read_text(encoding="utf-8").strip()
                if raw:
                    for row in json.loads(raw):
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO expenses
                            (order_id, timestamp, category, vendor, amount_inr, gst_status, approved_by)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                row["order_id"],
                                row["timestamp"],
                                row["category"],
                                row["vendor"],
                                int(row["amount_inr"]),
                                row["gst_status"],
                                row["approved_by"],
                            ),
                        )

            # 2. Migrate .silky_sessions.json if DB sessions table is empty.
            sess_count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            if not legacy_sessions_path.exists() and legacy_sessions_path.name == ".silky_sessions.json":
                legacy_sessions_path = legacy_sessions_path.with_name(".speakonce_sessions.json")
            if sess_count == 0 and legacy_sessions_path.exists():
                raw = legacy_sessions_path.read_text(encoding="utf-8").strip()
                if raw:
                    sessions_map = json.loads(raw)
                    if isinstance(sessions_map, dict):
                        now = _now_ist(self.settings.coordinator_profile.timezone)
                        for sid, payload in sessions_map.items():
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO sessions (session_id, state, updated_at, payload_json)
                                VALUES (?, ?, ?, ?)
                                """,
                                (
                                    sid,
                                    str(payload.get("state") or "IDLE"),
                                    now,
                                    json.dumps(payload, ensure_ascii=False),
                                ),
                            )
            conn.commit()

        # 3. Probe Firestore connectivity cleanly without blocking startup indefinitely.
        if self._firestore is not None:
            try:
                ok, detail = self._firestore.check_ready()
                if ok:
                    self._restore_firestore_sync()
                self._firestore_active = ok
                self._status_detail = detail
            except Exception as exc:
                logger.warning("Firestore restore failed (%s)", type(exc).__name__)
                self._firestore_active = False
                self._status_detail = "Firestore restore failed. SQLite active."
        else:
            self._firestore_active = False
            self._status_detail = f"SQLite database ({self.db_path.name})"

        if self.settings.firestore_required and not self._firestore_active:
            raise RuntimeError(self._status_detail)

        # 4. Hydrate Settings from stored office_config (Firestore first if present, else SQLite).
        self._load_and_apply_office_config_sync()

        # 5. Backfill any existing SQLite rows not yet present in Cloud Firestore.
        if self._firestore is not None and self._firestore_active:
            self._backfill_firestore_sync()

    def _restore_firestore_sync(self) -> None:
        """Restore missing local records before SessionManager loads its state."""
        cloud = self._firestore
        if cloud is None:
            return
        tables = {
            "silky_expenses": ("expenses", (
                "order_id", "timestamp", "category", "vendor", "amount_inr", "gst_status", "approved_by",
            )),
            "silky_memories": ("agent_memories", (
                "memory_key", "category", "value", "reward_score", "hit_count", "source",
                "last_used_at", "created_at",
            )),
        }
        with self._lock, closing(self._connect()) as conn, conn:
            for doc_id, payload in cloud.list_documents("silky_sessions"):
                conn.execute(
                    "INSERT OR IGNORE INTO sessions (session_id,state,updated_at,payload_json) VALUES (?,?,?,?)",
                    (doc_id, payload.get("state", "IDLE"), _now_ist(), json.dumps(payload, ensure_ascii=False)),
                )
            for collection, (table, fields) in tables.items():
                placeholders = ",".join("?" for _ in fields)
                conn.executemany(
                    f"INSERT OR IGNORE INTO {table} ({','.join(fields)}) VALUES ({placeholders})",
                    (tuple(row[field] for field in fields)
                     for _, row in cloud.list_documents(collection)),
                )
            fields = (
                "turn_id", "session_id", "seq", "speaker", "channel", "text", "state",
                "quote_version", "latency_ms", "created_at",
            )
            conn.executemany(
                f"INSERT OR IGNORE INTO conversation_turns ({','.join(fields)}) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (tuple(turn.get(field) for field in fields)
                 for _, doc in cloud.list_documents("silky_conversations")
                 for turn in doc.get("turns", [])),
            )

    def _backfill_firestore_sync(self) -> None:
        if self._firestore is None or not self._firestore_active:
            return
        try:
            if "office_profile" not in self._firestore.list_document_ids("silky_config"):
                self._firestore.upsert_document(
                    "silky_config", "office_profile", self.current_office_dict()
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Firestore office_profile backfill skipped (%s)", type(exc).__name__)

        for collection, key_col, rows in (
            ("silky_memories", "memory_key", self.list_memories_sync(limit=200)),
            ("silky_expenses", "order_id", self.list_expenses_sync()),
        ):
            if not rows:
                continue
            try:
                existing = self._firestore.list_document_ids(collection)
                for row in rows:
                    doc_id = str(row.get(key_col) or "")
                    if doc_id and doc_id not in existing:
                        self._firestore.upsert_document(collection, doc_id, row)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Firestore %s backfill skipped (%s)", collection, type(exc).__name__)

        sessions = self.load_sessions_sync()
        if sessions:
            try:
                existing_sids = self._firestore.list_document_ids("silky_sessions")
                for sid, payload in sessions.items():
                    if sid not in existing_sids:
                        self._firestore.upsert_document("silky_sessions", sid, payload)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Firestore silky_sessions backfill skipped (%s)", type(exc).__name__)

        convs = self.list_conversations_map_sync()
        if convs:
            try:
                existing_cids = self._firestore.list_document_ids("silky_conversations")
                for sid, turns in convs.items():
                    if sid not in existing_cids and turns:
                        self._firestore.upsert_document(
                            "silky_conversations",
                            sid,
                            {
                                "session_id": sid,
                                "updated_at": turns[-1]["created_at"],
                                "turn_count": len(turns),
                                "turns": turns,
                            },
                        )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Firestore silky_conversations backfill skipped (%s)", type(exc).__name__)

    def _load_and_apply_office_config_sync(self) -> None:
        row_data: Optional[dict[str, Any]] = None
        if self._firestore is not None and self._firestore_active:
            try:
                row_data = self._firestore.get_document("silky_config", "office_profile")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Firestore office_profile read failed (%s)", type(exc).__name__)

        if row_data is None:
            with self._lock, closing(self._connect()) as conn:
                row = conn.execute("SELECT * FROM office_config WHERE id = 'default'").fetchone()
                if row is not None:
                    row_data = dict(row)

        if row_data:
            self._apply_office_dict_to_settings(row_data)
            # Keep SQLite and Firestore aligned when migrating in either direction.
            self._save_office_sqlite_sync(row_data)
        else:
            # Seed initial office_config row cleanly from current settings defaults.
            seed = self.current_office_dict()
            self._save_office_sqlite_sync(seed)
            if self._firestore is not None and self._firestore_active:
                try:
                    self._firestore.upsert_document("silky_config", "office_profile", seed)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Firestore seed skipped (%s)", type(exc).__name__)

    def current_office_dict(self) -> dict[str, Any]:
        p = self.settings.coordinator_profile
        c = self.settings.budget_caps
        return {
            "office_configured": bool(p.office_configured),
            "office_name": p.office_name,
            "office_location": p.office_location,
            "default_delivery_location": p.default_delivery_location,
            "contact_phone": p.contact_phone,
            "approver_name": p.approver_name,
            "cab_inr": int(c.cab_inr),
            "meal_inr": int(c.meal_inr),
            "per_head_inr": int(c.per_head_inr),
            "updated_at": _now_ist(p.timezone),
        }

    def _apply_office_dict_to_settings(self, data: dict[str, Any]) -> None:
        self.settings.coordinator_profile = CoordinatorProfile(
            office_configured=bool(data.get("office_configured", False)),
            office_name=str(data.get("office_name") or "").strip(),
            office_location=str(data.get("office_location") or "Koramangala").strip() or "Koramangala",
            default_delivery_location=(
                str(data.get("default_delivery_location") or "Office").strip() or "Office"
            ),
            contact_phone=str(data.get("contact_phone") or "").strip(),
            timezone=self.settings.coordinator_profile.timezone,
            office_hours=self.settings.coordinator_profile.office_hours,
            approver_name=(
                str(data.get("approver_name") or "Demo coordinator").strip() or "Demo coordinator"
            ),
        )
        self.settings.budget_caps = BudgetCaps(
            cab_inr=int(data.get("cab_inr") or self.settings.budget_caps.cab_inr),
            meal_inr=int(data.get("meal_inr") or self.settings.budget_caps.meal_inr),
            per_head_inr=int(data.get("per_head_inr") or self.settings.budget_caps.per_head_inr),
        )

    def _save_office_sqlite_sync(self, data: dict[str, Any]) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO office_config
                (id, office_configured, office_name, office_location, default_delivery_location,
                 contact_phone, approver_name, cab_inr, meal_inr, per_head_inr, updated_at)
                VALUES ('default', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    office_configured = excluded.office_configured,
                    office_name = excluded.office_name,
                    office_location = excluded.office_location,
                    default_delivery_location = excluded.default_delivery_location,
                    contact_phone = excluded.contact_phone,
                    approver_name = excluded.approver_name,
                    cab_inr = excluded.cab_inr,
                    meal_inr = excluded.meal_inr,
                    per_head_inr = excluded.per_head_inr,
                    updated_at = excluded.updated_at
                """,
                (
                    1 if data.get("office_configured") else 0,
                    data["office_name"],
                    data["office_location"],
                    data["default_delivery_location"],
                    data["contact_phone"],
                    data["approver_name"],
                    int(data["cab_inr"]),
                    int(data["meal_inr"]),
                    int(data["per_head_inr"]),
                    str(data.get("updated_at") or _now_ist()),
                ),
            )
            conn.commit()

    def save_office_config_sync(
        self,
        *,
        office_name: str,
        office_location: str,
        contact_phone: str,
        approver_name: str,
        cab_inr: int,
        meal_inr: int,
        per_head_inr: int,
        office_configured: bool = True,
        source: str = "dashboard",
    ) -> dict[str, Any]:
        clean_name = office_name.strip()
        clean_addr = office_location.strip()
        delivery = f"{clean_name}, {clean_addr}" if clean_name else clean_addr
        data = {
            "office_configured": bool(office_configured and clean_addr),
            "office_name": clean_name,
            "office_location": clean_addr or "Koramangala",
            "default_delivery_location": delivery or "Office",
            "contact_phone": contact_phone.strip(),
            "approver_name": approver_name.strip() or "Demo coordinator",
            "cab_inr": int(cab_inr),
            "meal_inr": int(meal_inr),
            "per_head_inr": int(per_head_inr),
            "updated_at": _now_ist(self.settings.coordinator_profile.timezone),
        }
        self._apply_office_dict_to_settings(data)
        self._save_office_sqlite_sync(data)
        if data["office_configured"]:
            self.reinforce_memory_sync(
                "office_address",
                "office",
                clean_addr,
                reward_delta=0.6,
                source=source,
            )

        if self._firestore is not None:
            if not self._firestore_active:
                ok, detail = self._firestore.check_ready()
                self._firestore_active = ok
                self._status_detail = detail
            if self._firestore_active:
                try:
                    self._firestore.upsert_document("silky_config", "office_profile", data)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Firestore office_profile sync failed (%s)", type(exc).__name__)
        return data

    def reinforce_memory_sync(
        self,
        memory_key: str,
        category: str,
        value: str,
        *,
        reward_delta: float = 0.25,
        source: str = "conversation",
        sync_firestore: bool = True,
    ) -> Optional[dict[str, Any]]:
        clean_val = " ".join((value or "").strip().split())
        if not memory_key or not clean_val:
            return None
        alpha = max(0.05, min(1.0, float(reward_delta)))
        now = _now_ist(self.settings.coordinator_profile.timezone)
        with self._lock, closing(self._connect()) as conn:
            existing = conn.execute(
                "SELECT * FROM agent_memories WHERE memory_key = ?", (memory_key,)
            ).fetchone()
            if existing is None:
                # Normalized RL confidence weight in [0.0, 1.0] initialized via EMA from neutral prior 0.5.
                score = round(min(1.0, 0.5 + alpha * 0.5), 2)
                record = {
                    "memory_key": memory_key,
                    "category": category,
                    "value": clean_val,
                    "reward_score": score,
                    "hit_count": 1,
                    "source": source,
                    "last_used_at": now,
                    "created_at": now,
                }
                conn.execute(
                    """
                    INSERT INTO agent_memories
                    (memory_key, category, value, reward_score, hit_count, source, last_used_at, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["memory_key"],
                        record["category"],
                        record["value"],
                        record["reward_score"],
                        record["hit_count"],
                        record["source"],
                        record["last_used_at"],
                        record["created_at"],
                    ),
                )
            elif str(existing["value"]).strip().lower() == clean_val.lower():
                prior = min(1.0, max(0.0, float(existing["reward_score"])))
                score = round(min(1.0, prior + alpha * (1.0 - prior)), 2)
                hits = int(existing["hit_count"]) + 1
                record = {
                    "memory_key": memory_key,
                    "category": category,
                    "value": clean_val,
                    "reward_score": score,
                    "hit_count": hits,
                    "source": source or str(existing["source"]),
                    "last_used_at": now,
                    "created_at": str(existing["created_at"]),
                }
                conn.execute(
                    """
                    UPDATE agent_memories
                    SET value = ?, reward_score = ?, hit_count = ?, source = ?, last_used_at = ?
                    WHERE memory_key = ?
                    """,
                    (clean_val, score, hits, record["source"], now, memory_key),
                )
            else:
                # Contradictory update: replace immediately on strong explicit override or when
                # decayed confidence drops below 0.50; otherwise decay prior confidence in [0.0, 1.0].
                prior = min(1.0, max(0.0, float(existing["reward_score"])))
                decayed = round(max(0.0, prior * 0.65), 2)
                if alpha >= 0.5 or decayed < 0.5:
                    score = round(min(1.0, 0.5 + alpha * 0.5), 2)
                    hits = 1
                    stored_val = clean_val
                    stored_src = source
                else:
                    score = max(0.05, decayed)
                    hits = int(existing["hit_count"])
                    stored_val = str(existing["value"])
                    stored_src = str(existing["source"])
                record = {
                    "memory_key": memory_key,
                    "category": category,
                    "value": stored_val,
                    "reward_score": score,
                    "hit_count": hits,
                    "source": stored_src,
                    "last_used_at": now,
                    "created_at": str(existing["created_at"]),
                }
                conn.execute(
                    """
                    UPDATE agent_memories
                    SET value = ?, reward_score = ?, hit_count = ?, source = ?, last_used_at = ?
                    WHERE memory_key = ?
                    """,
                    (stored_val, score, hits, stored_src, now, memory_key),
                )
            conn.commit()

        if sync_firestore and self._firestore is not None and self._firestore_active:
            try:
                self._firestore.upsert_document("silky_memories", memory_key, record)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Firestore memory sync skipped (%s)", type(exc).__name__)
        return record

    def _mirror_memory_bg(self, memory_key: str, record: dict[str, Any]) -> None:
        if self._firestore is None or not self._firestore_active:
            return
        try:
            self._firestore.upsert_document("silky_memories", memory_key, record)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Firestore memory sync skipped (%s)", type(exc).__name__)

    async def reinforce_memory(
        self,
        memory_key: str,
        category: str,
        value: str,
        *,
        reward_delta: float = 0.25,
        source: str = "conversation",
    ) -> Optional[dict[str, Any]]:
        record = await asyncio.to_thread(
            self.reinforce_memory_sync,
            memory_key,
            category,
            value,
            reward_delta=reward_delta,
            source=source,
            sync_firestore=False,
        )
        if record is not None and self._firestore is not None and self._firestore_active:
            self._schedule_bg(lambda: self._mirror_memory_bg(memory_key, record))
        return record

    def list_memories_sync(self, *, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT memory_key, category, value, reward_score, hit_count, source, last_used_at, created_at
                FROM agent_memories
                ORDER BY reward_score DESC, hit_count DESC, last_used_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    async def list_memories(self, *, limit: int = 12) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.list_memories_sync, limit=limit)

    def get_memory_sync(self, memory_key: str) -> Optional[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM agent_memories WHERE memory_key = ?", (memory_key,)
            ).fetchone()
        return dict(row) if row is not None else None

    def delete_memory_sync(self, memory_key: str) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("DELETE FROM agent_memories WHERE memory_key = ?", (memory_key,))
            if memory_key == "office_address":
                conn.execute("UPDATE office_config SET office_configured = 0 WHERE id = 'default'")
            conn.commit()
        if memory_key == "office_address":
            self.settings.coordinator_profile.office_configured = False
        if self._firestore is not None and self._firestore_active:
            try:
                self._firestore.delete_document("silky_memories", memory_key)
                if memory_key == "office_address":
                    self._firestore.upsert_document(
                        "silky_config", "office_profile", self.current_office_dict()
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Firestore memory delete skipped (%s)", type(exc).__name__)

    async def delete_memory(self, memory_key: str) -> None:
        previous = self._last_mirror_task
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        await asyncio.to_thread(self.delete_memory_sync, memory_key)

    async def save_office_config(self, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.save_office_config_sync, **kwargs)

    def load_sessions_sync(self) -> dict[str, dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute("SELECT session_id, payload_json FROM sessions").fetchall()
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                parsed = json.loads(row["payload_json"])
                sid = row["session_id"]
                out[sid] = parsed
                self._synced_session_hashes[sid] = hashlib.sha256(
                    json.dumps(parsed, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
            except json.JSONDecodeError:
                continue
        return out

    def _save_sessions_sqlite_sync(self, records_payloads: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
        now = _now_ist(self.settings.coordinator_profile.timezone)
        dirty: list[tuple[str, dict[str, Any]]] = []
        with self._lock, closing(self._connect()) as conn:
            for sid, payload in records_payloads.items():
                encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
                digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
                if self._synced_session_hashes.get(sid) != digest:
                    dirty.append((sid, payload))
                    self._synced_session_hashes[sid] = digest
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, state, updated_at, payload_json)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        state = excluded.state,
                        updated_at = excluded.updated_at,
                        payload_json = excluded.payload_json
                    """,
                    (
                        sid,
                        str(payload.get("state") or "IDLE"),
                        now,
                        json.dumps(payload, ensure_ascii=False),
                    ),
                )
            if records_payloads:
                placeholders = ",".join("?" for _ in records_payloads)
                conn.execute(
                    f"DELETE FROM sessions WHERE session_id NOT IN ({placeholders})",
                    list(records_payloads.keys()),
                )
            else:
                conn.execute("DELETE FROM sessions")
            conn.commit()
        return dirty

    def _mirror_sessions_bg(self, dirty: list[tuple[str, dict[str, Any]]]) -> None:
        if self._firestore is None or not self._firestore_active or not dirty:
            return
        for sid, payload in dirty:
            try:
                self._firestore.upsert_document("silky_sessions", sid, payload)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Firestore session sync skipped (%s)", type(exc).__name__)

    def save_sessions_sync(self, records_payloads: dict[str, dict[str, Any]]) -> None:
        dirty = self._save_sessions_sqlite_sync(records_payloads)
        self._mirror_sessions_bg(dirty)

    async def save_sessions(self, records_payloads: dict[str, dict[str, Any]]) -> None:
        dirty = await asyncio.to_thread(self._save_sessions_sqlite_sync, records_payloads)
        if dirty and self._firestore is not None and self._firestore_active:
            self._schedule_bg(lambda: self._mirror_sessions_bg(dirty))

    def upsert_expense_sync(self, row: dict[str, Any]) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as conn:
            existing = conn.execute(
                "SELECT * FROM expenses WHERE order_id = ?", (row["order_id"],)
            ).fetchone()
            if existing is not None:
                for field in ("category", "vendor", "amount_inr"):
                    if existing[field] != row[field]:
                        raise ValueError(f"Conflicting expense for receipt {row['order_id']}.")
                return dict(existing)
            conn.execute(
                """
                INSERT INTO expenses
                (order_id, timestamp, category, vendor, amount_inr, gst_status, approved_by)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["order_id"],
                    row["timestamp"],
                    row["category"],
                    row["vendor"],
                    int(row["amount_inr"]),
                    row["gst_status"],
                    row["approved_by"],
                ),
            )
            conn.commit()

        if self._firestore is not None and self._firestore_active:
            try:
                self._firestore.upsert_document("silky_expenses", row["order_id"], row)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Firestore expense sync failed (%s)", type(exc).__name__)
        return row

    async def upsert_expense(self, row: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(self.upsert_expense_sync, row)

    def list_expenses_sync(self) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT timestamp, order_id, category, vendor, amount_inr, gst_status, approved_by "
                "FROM expenses ORDER BY rowid ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    async def list_expenses(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.list_expenses_sync)

    def append_conversation_turn_sync(
        self,
        session_id: str,
        *,
        speaker: str,
        channel: str,
        text: str,
        state: str,
        quote_version: int = 0,
        latency_ms: Optional[int] = None,
        sync_firestore: bool = True,
    ) -> Optional[dict[str, Any]]:
        res = self._append_conversation_turn_sqlite(
            session_id,
            speaker=speaker,
            channel=channel,
            text=text,
            state=state,
            quote_version=quote_version,
            latency_ms=latency_ms,
        )
        if res is None:
            return None
        record, turns_payload = res
        if sync_firestore and self._firestore is not None and self._firestore_active:
            self._mirror_conversation_bg(session_id, record["created_at"], turns_payload)
        return record

    def _append_conversation_turn_sqlite(
        self,
        session_id: str,
        *,
        speaker: str,
        channel: str,
        text: str,
        state: str,
        quote_version: int = 0,
        latency_ms: Optional[int] = None,
    ) -> Optional[tuple[dict[str, Any], list[dict[str, Any]]]]:
        clean_text = (text or "").strip()
        if not session_id or not clean_text:
            return None
        now = _now_ist(self.settings.coordinator_profile.timezone)
        with self._lock, closing(self._connect()) as conn:
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM conversation_turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            record = {
                "turn_id": f"turn-{uuid.uuid4().hex[:12]}",
                "session_id": session_id,
                "seq": int(seq),
                "speaker": speaker,
                "channel": channel,
                "text": clean_text,
                "state": state,
                "quote_version": int(quote_version),
                "latency_ms": latency_ms,
                "created_at": now,
            }
            conn.execute(
                """
                INSERT INTO conversation_turns
                (turn_id, session_id, seq, speaker, channel, text, state, quote_version, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["turn_id"],
                    record["session_id"],
                    record["seq"],
                    record["speaker"],
                    record["channel"],
                    record["text"],
                    record["state"],
                    record["quote_version"],
                    record["latency_ms"],
                    record["created_at"],
                ),
            )
            conn.commit()
            all_rows = conn.execute(
                """
                SELECT turn_id, session_id, seq, speaker, channel, text, state, quote_version, latency_ms, created_at
                FROM conversation_turns
                WHERE session_id = ?
                ORDER BY seq ASC
                """,
                (session_id,),
            ).fetchall()
            turns_payload = [dict(r) for r in all_rows]
        return record, turns_payload

    def _mirror_conversation_bg(
        self, session_id: str, updated_at: str, turns_payload: list[dict[str, Any]]
    ) -> None:
        if self._firestore is None or not self._firestore_active:
            return
        try:
            self._firestore.upsert_document(
                "silky_conversations",
                session_id,
                {
                    "session_id": session_id,
                    "updated_at": updated_at,
                    "turn_count": len(turns_payload),
                    "turns": turns_payload,
                },
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Firestore conversation sync skipped (%s)", type(exc).__name__)

    async def append_conversation_turn(
        self,
        session_id: str,
        *,
        speaker: str,
        channel: str,
        text: str,
        state: str,
        quote_version: int = 0,
        latency_ms: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        res = await asyncio.to_thread(
            self._append_conversation_turn_sqlite,
            session_id,
            speaker=speaker,
            channel=channel,
            text=text,
            state=state,
            quote_version=quote_version,
            latency_ms=latency_ms,
        )
        if res is None:
            return None
        record, turns_payload = res
        if self._firestore is not None and self._firestore_active:
            self._schedule_bg(
                lambda: self._mirror_conversation_bg(
                    session_id, record["created_at"], turns_payload
                )
            )
        return record

    def list_conversation_turns_sync(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT turn_id, session_id, seq, speaker, channel, text, state, quote_version, latency_ms, created_at
                FROM conversation_turns
                WHERE session_id = ?
                ORDER BY seq ASC
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    async def list_conversation_turns(self, session_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.list_conversation_turns_sync, session_id)

    def list_conversations_map_sync(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT turn_id, session_id, seq, speaker, channel, text, state, quote_version, latency_ms, created_at
                FROM conversation_turns
                ORDER BY session_id ASC, seq ASC
                """
            ).fetchall()
        out: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            item = dict(r)
            out.setdefault(item["session_id"], []).append(item)
        return out

    async def list_conversations_map(self) -> dict[str, list[dict[str, Any]]]:
        return await asyncio.to_thread(self.list_conversations_map_sync)
