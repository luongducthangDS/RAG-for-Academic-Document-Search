"""
history.py
──────────
Lưu và tải lịch sử trò chuyện ra file JSON theo từng phiên.
Ngoài transcript, mỗi phiên còn lưu metadata để tiện theo dõi khi chia sẻ app.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4


HISTORY_DIR = Path(__file__).resolve().parent / "chat_history"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)


def _session_path(session_id: str) -> Path:
    return HISTORY_DIR / f"{session_id}.json"


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _make_label(session_id: str, created_at: str | None) -> str:
    if created_at:
        try:
            ts = datetime.fromisoformat(created_at)
            return ts.strftime("%d/%m/%Y %H:%M")
        except ValueError:
            pass
    try:
        ts = datetime.strptime(session_id[:15], "%Y%m%d_%H%M%S")
        return ts.strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return session_id


def _normalize_payload(session_id: str, data) -> dict:
    if isinstance(data, list):
        now = _now_iso()
        return {
            "session_id": session_id,
            "created_at": now,
            "updated_at": now,
            "metadata": {},
            "messages": data,
        }

    payload = dict(data or {})
    payload.setdefault("session_id", session_id)
    payload.setdefault("created_at", _now_iso())
    payload.setdefault("updated_at", payload["created_at"])
    payload.setdefault("metadata", {})
    payload.setdefault("messages", [])
    return payload


def new_session_id() -> str:
    """Tạo session ID mới đủ phân biệt nhiều người dùng cùng lúc."""
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"


def load_session(session_id: str) -> dict:
    """Đọc toàn bộ payload của một phiên. Trả về payload rỗng nếu chưa có."""
    path = _session_path(session_id)
    if not path.exists():
        return {
            "session_id": session_id,
            "created_at": None,
            "updated_at": None,
            "metadata": {},
            "messages": [],
        }
    with open(path, encoding="utf-8") as f:
        return _normalize_payload(session_id, json.load(f))


def load_history(session_id: str) -> list[dict]:
    """Giữ tương thích với API cũ: chỉ trả về messages."""
    return load_session(session_id).get("messages", [])


def save_history(
    session_id: str,
    messages: list[dict],
    metadata: dict | None = None,
) -> None:
    """Ghi toàn bộ messages và metadata của một phiên ra file JSON."""
    existing = load_session(session_id)
    created_at = existing.get("created_at") or _now_iso()
    merged_metadata = dict(existing.get("metadata", {}))
    if metadata:
        merged_metadata.update(metadata)

    payload = {
        "session_id": session_id,
        "created_at": created_at,
        "updated_at": _now_iso(),
        "metadata": merged_metadata,
        "messages": messages,
    }

    path = _session_path(session_id)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def list_sessions() -> list[dict]:
    """
    Trả về danh sách session đã lưu, sắp xếp mới nhất trước.
    Mỗi phần tử có nhãn, metadata và thống kê cơ bản để hiển thị nhanh.
    """
    sessions = []
    for path in sorted(HISTORY_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        payload = load_session(path.stem)
        messages = payload.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        first_question = user_messages[0]["content"] if user_messages else ""
        last_question = user_messages[-1]["content"] if user_messages else ""
        sessions.append(
            {
                "id": path.stem,
                "label": _make_label(path.stem, payload.get("created_at")),
                "path": path,
                "created_at": payload.get("created_at"),
                "updated_at": payload.get("updated_at"),
                "metadata": payload.get("metadata", {}),
                "message_count": len(messages),
                "question_count": len(user_messages),
                "first_question": first_question,
                "last_question": last_question,
            }
        )
    return sessions


def list_recent_questions(limit: int = 20) -> list[dict]:
    """Gom các câu hỏi gần đây từ mọi phiên để tiện theo dõi."""
    rows: list[dict] = []
    for session in list_sessions():
        payload = load_session(session["id"])
        metadata = payload.get("metadata", {})
        for index, message in enumerate(payload.get("messages", []), start=1):
            if message.get("role") != "user":
                continue
            rows.append(
                {
                    "session_id": session["id"],
                    "label": session["label"],
                    "asked_at": message.get("created_at") or payload.get("updated_at"),
                    "question": message.get("content", ""),
                    "user_name": metadata.get("user_name", ""),
                    "client_ip": metadata.get("client_ip", ""),
                    "user_agent": metadata.get("user_agent", ""),
                    "index": index,
                }
            )
    rows.sort(key=lambda row: row.get("asked_at") or "", reverse=True)
    return rows[:limit]


def delete_session(session_id: str) -> None:
    """Xoá file lịch sử của một session."""
    path = _session_path(session_id)
    if path.exists():
        path.unlink()
