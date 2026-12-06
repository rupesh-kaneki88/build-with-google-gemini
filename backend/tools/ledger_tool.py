"""Atomic local expense ledger and optional Google Sheets mirror."""

import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from backend.config import REPO_ROOT

DEFAULT_LEDGER_PATH = REPO_ROOT / "expenses.json"
DEFAULT_TIMEZONE = "Asia/Kolkata"

_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, asyncio.Lock] = {}
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


class ExpenseRow(BaseModel):
    """Exact 7-field expense ledger row shared with the receipt panel."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str
    order_id: str
    category: Literal["cab", "food"]
    vendor: str
    amount_inr: int = Field(gt=0)
    gst_status: str = "GST Verified"
    approved_by: str = "Demo coordinator"


def _get_thread_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[resolved] = lock
        return lock


def _read_rows_sync(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in expense ledger {path}")
    return [ExpenseRow.model_validate(item).model_dump() for item in data]


def _write_rows_atomic_sync(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def current_ist_timestamp() -> str:
    return datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).replace(microsecond=0).isoformat()


async def log_expense(
    order_id: str,
    category: Literal["cab", "food"],
    vendor: str,
    amount_inr: int,
    gst_status: str = "GST Verified",
    approved_by: str = "Demo coordinator",
    timestamp: Optional[str] = None,
    *,
    ledger_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Atomically upsert a confirmed vendor receipt into the local JSON ledger."""
    target = Path(ledger_path or DEFAULT_LEDGER_PATH)
    row = ExpenseRow(
        timestamp=timestamp or current_ist_timestamp(),
        order_id=order_id.strip(),
        category=category,
        vendor=vendor.strip(),
        amount_inr=amount_inr,
        gst_status=gst_status.strip() or "GST Verified",
        approved_by=approved_by.strip() or "Demo coordinator",
    )

    def _upsert() -> dict[str, Any]:
        lock = _get_thread_lock(target)
        with lock:
            rows = _read_rows_sync(target)
            for existing in rows:
                if existing["order_id"] == row.order_id:
                    for field in ("category", "vendor", "amount_inr"):
                        if existing[field] != getattr(row, field):
                            raise ValueError(f"Conflicting expense for receipt {row.order_id}.")
                    return existing
            rows.append(row.model_dump())
            _write_rows_atomic_sync(target, rows)
            return rows[-1]

    return await asyncio.to_thread(_upsert)


async def get_all_expenses(ledger_path: Optional[Path] = None) -> list[dict[str, Any]]:
    """Return all recorded expense rows from the local JSON ledger."""
    target = Path(ledger_path or DEFAULT_LEDGER_PATH)

    def _read() -> list[dict[str, Any]]:
        lock = _get_thread_lock(target)
        with lock:
            return _read_rows_sync(target)

    return await asyncio.to_thread(_read)


SHEET_HEADERS = [
    "Timestamp",
    "Order ID",
    "Category",
    "Vendor",
    "Amount (INR)",
    "GST Status",
    "Approved By",
]


def _normalize_header_token(cell: str) -> str:
    return cell.strip().lower().replace("_", " ").replace("(", "").replace(")", "")


def _is_header_row(row: list[str]) -> bool:
    if len(row) < 2:
        return False
    return (
        _normalize_header_token(row[0]) == "timestamp"
        and _normalize_header_token(row[1]) == "order id"
    )


def _open_sheet_worksheet(
    sheet_id: str,
    credentials_path: str = "",
    *,
    service_account_email: str = "",
) -> Any:
    import gspread  # type: ignore[import-not-found]

    if service_account_email:
        import google.auth
        from google.auth import impersonated_credentials

        source, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        delegated = impersonated_credentials.Credentials(
            source_credentials=source,
            target_principal=service_account_email,
            target_scopes=["https://www.googleapis.com/auth/spreadsheets"],
            lifetime=900,
        )
        client = gspread.authorize(delegated)
    elif credentials_path:
        client = gspread.service_account(filename=Path(credentials_path).expanduser())
    else:
        client = gspread.service_account()
    return client.open_by_key(sheet_id).sheet1


def _ensure_sheet_headers_sync(worksheet: Any, existing_records: list[list[str]]) -> bool:
    """Ensure Row 1 contains the ledger column headers. Returns True if row 1 was already a header."""
    if not existing_records:
        worksheet.append_row(SHEET_HEADERS)
        return True
    if _is_header_row(existing_records[0]):
        return True
    if all(not cell.strip() for cell in existing_records[0]):
        worksheet.update(values=[SHEET_HEADERS], range_name="A1:G1")
        return True
    worksheet.insert_row(SHEET_HEADERS, index=1)
    return False


def ensure_sheet_headers(
    sheet_id: str,
    credentials_path: str = "",
    *,
    service_account_email: str = "",
) -> Optional[str]:
    """Ensure Row 1 in the configured Google Sheet has expense column headers."""
    if not sheet_id:
        return None
    try:
        worksheet = _open_sheet_worksheet(
            sheet_id, credentials_path, service_account_email=service_account_email
        )
        _ensure_sheet_headers_sync(worksheet, worksheet.get_all_values())
    except Exception as exc:  # noqa: BLE001
        return f"Google Sheets header check failed ({type(exc).__name__}): {exc}"
    return None


def _mirror_to_sheet_sync(
    rows: list[dict[str, Any]],
    sheet_id: str,
    credentials_path: str = "",
    *,
    service_account_email: str = "",
) -> Optional[str]:
    if not sheet_id or not rows:
        return None
    try:
        import gspread  # noqa: F401 - type: ignore[import-not-found]
    except ImportError:
        return "Google Sheets mirror skipped: gspread is not installed."

    try:
        worksheet = _open_sheet_worksheet(
            sheet_id, credentials_path, service_account_email=service_account_email
        )
        existing_records = worksheet.get_all_values()
        had_header = _ensure_sheet_headers_sync(worksheet, existing_records)
        data_rows = existing_records[1:] if (existing_records and had_header) else existing_records
        existing_ids = {
            record[1].strip()
            for record in data_rows
            if len(record) > 1 and record[1].strip()
        }
        for row in rows:
            if row["order_id"] in existing_ids:
                continue
            worksheet.append_row(
                [
                    row["timestamp"],
                    row["order_id"],
                    row["category"],
                    row["vendor"],
                    row["amount_inr"],
                    row["gst_status"],
                    row["approved_by"],
                ]
            )
            existing_ids.add(row["order_id"])
    except Exception as exc:  # noqa: BLE001 - sheet errors must never break local ledger
        return f"Google Sheets mirror failed ({type(exc).__name__}): {exc}"
    return None


async def mirror_expenses_to_sheet(
    rows: list[dict[str, Any]],
    sheet_id: str,
    credentials_path: str = "",
    *,
    service_account_email: str = "",
) -> Optional[str]:
    """Best-effort mirror of confirmed local rows to Google Sheets when SHEET_ID is set."""
    if not sheet_id:
        return None
    return await asyncio.to_thread(
        _mirror_to_sheet_sync, rows, sheet_id, credentials_path,
        service_account_email=service_account_email,
    )
