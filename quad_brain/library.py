"""Cross-project scientific library index (profile-level, read-only across projects) (WS-8.6)."""
from __future__ import annotations

import contextlib
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from .drive_memory import _latest_claim

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


def _now_iso(clock: Callable[[], datetime] | None = None) -> str:
    dt = (clock() if clock else datetime.now(timezone.utc)).astimezone(timezone.utc)
    return dt.isoformat(timespec="seconds")


class CrossProjectLibrary:
    """Profile-level searchable index of claims, negatives, lessons, results, and Drive documents."""

    def __init__(self, db_path: str | Path, *, clock: Callable[[], datetime] | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=15)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=15000")
            yield db
            db.commit()
        finally:
            db.close()

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS library_entries (
                entry_id TEXT PRIMARY KEY,
                project TEXT NOT NULL,
                kind TEXT NOT NULL,
                record_id TEXT NOT NULL,
                title TEXT NOT NULL,
                excerpt TEXT NOT NULL,
                status TEXT NOT NULL,
                author TEXT,
                tokens TEXT NOT NULL,
                drive_path TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""")

    def upsert_entry(
        self,
        *,
        project: str,
        kind: str,
        record_id: str,
        title: str,
        excerpt: str,
        status: str,
        drive_path: str,
        author: str | None = None,
    ) -> None:
        identity_kind = "claim" if kind == "negative" else kind
        entry_id = f"{project}:{identity_kind}:{record_id}"
        toks = " ".join(sorted(set(_tokens(f"{title} {excerpt} {status} {author or ''}"))))
        now = _now_iso(self._clock)
        with self._connect() as db:
            db.execute(
                "INSERT INTO library_entries(entry_id,project,kind,record_id,title,excerpt,status,author,tokens,drive_path,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(entry_id) DO UPDATE SET kind=excluded.kind, title=excluded.title, "
                "excerpt=excluded.excerpt, status=excluded.status, author=excluded.author, "
                "tokens=excluded.tokens, drive_path=excluded.drive_path, updated_at=excluded.updated_at "
                "WHERE (kind,title,excerpt,status,author,tokens,drive_path) IS NOT "
                "(excluded.kind,excluded.title,excluded.excerpt,excluded.status,excluded.author,excluded.tokens,excluded.drive_path)",
                (entry_id, project, kind, record_id, title[:200], excerpt[:500], status[:60],
                 (author or "")[:120], toks, drive_path[:300], now),
            )

    def sync_from_snapshots(self, snapshots: Mapping[str, Mapping[str, Any]]) -> int:
        """Index claims, negatives, results, and lessons across all projects without mutating any project."""
        count = 0
        for proj, snap in sorted(snapshots.items()):
            know = snap.get("knowledge") or {}
            for cid, slot in sorted((know.get("claims") or {}).items()):
                if not isinstance(slot, Mapping):
                    continue
                cur, _ = _latest_claim(slot, cid)
                text = str(cur.get("text") or cur.get("statement") or "")
                status = str(cur.get("status") or "proposed")
                kind = "negative" if status in {"refuted", "withdrawn"} else "claim"
                self.upsert_entry(
                    project=proj, kind=kind, record_id=cid,
                    title=text[:120] or cid, excerpt=text[:500], status=status,
                    author=str(cur.get("actor") or cur.get("author") or ""),
                    drive_path=f"projects/{proj}/knowledge/claims/{cid}.md",
                )
                count += 1
            res = snap.get("research") or {}
            for rid, r in sorted((res.get("results") or {}).items()):
                if not isinstance(r, Mapping):
                    continue
                summary = str(r.get("summary") or "")
                self.upsert_entry(
                    project=proj, kind="result", record_id=rid,
                    title=f"{r.get('task_id', rid)}: {summary[:100]}", excerpt=summary[:500],
                    status=str(r.get("status") or ""),
                    author=str(r.get("author_id") or r.get("agent_id") or ""),
                    drive_path=f"projects/{proj}/results/{rid}.md",
                )
                count += 1
            dossiers = (snap.get("expertise") or {}).get("dossiers") or {}
            if isinstance(dossiers, Mapping):
                for aid, d in sorted(dossiers.items()):
                    if not isinstance(d, Mapping):
                        continue
                    for lid, l in sorted((d.get("lessons") or {}).items()):
                        if not isinstance(l, Mapping):
                            continue
                        self.upsert_entry(
                            project=proj, kind="lesson", record_id=f"{aid}:{lid}",
                            title=str(l.get("title") or lid),
                            excerpt=str(l.get("guidance") or "")[:500],
                            status=str(l.get("lesson_kind") or "lesson"),
                            author=aid,
                            drive_path=f"AGENTS/{aid}/PROFILE.md",
                        )
                        count += 1
        return count

    def search(
        self,
        query: str,
        *,
        exclude_project: str | None = None,
        kind: str | None = None,
        author: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """IDF-weighted token overlap search; disproved/refuted entries are kept with status visible."""
        q_toks = set(_tokens(query))
        if not q_toks:
            return []
        with self._connect() as db:
            rows = [dict(r) for r in db.execute("SELECT * FROM library_entries").fetchall()]
        filtered = []
        for r in rows:
            if exclude_project and r["project"] == exclude_project:
                continue
            if kind and r["kind"] != kind:
                continue
            if author and r.get("author") != author:
                continue
            filtered.append(r)
        if not filtered:
            return []
        df: Counter[str] = Counter()
        doc_tokens: list[set[str]] = []
        for r in filtered:
            tset = set(str(r["tokens"]).split())
            doc_tokens.append(tset)
            for t in tset:
                df[t] += 1
        n_docs = len(filtered)
        scored: list[tuple[float, dict[str, Any]]] = []
        for r, tset in zip(filtered, doc_tokens):
            overlap = q_toks & tset
            if not overlap:
                continue
            score = sum(math.log((n_docs + 1) / (df[t] + 1)) + 1.0 for t in overlap)
            scored.append((score, {
                "entry_id": r["entry_id"], "project": r["project"], "kind": r["kind"],
                "record_id": r["record_id"], "title": r["title"], "excerpt": r["excerpt"],
                "status": r["status"], "author": r["author"], "drive_path": r["drive_path"],
                "score": round(score, 3),
            }))
        scored.sort(key=lambda x: (-x[0], x[1]["entry_id"]))
        return [item for _, item in scored[:max(1, int(limit))]]

    def render_index_md(self, *, now: str | None = None) -> str:
        ts = now or _now_iso(self._clock)
        with self._connect() as db:
            rows = [dict(r) for r in db.execute(
                "SELECT * FROM library_entries ORDER BY project ASC, kind ASC, record_id ASC LIMIT 500"
            ).fetchall()]
        lines = [
            f"<!-- QUAD-MANAGED | LIBRARY/INDEX.md | updated {ts} -->",
            f"# Cross-Project Scientific Library (updated {ts})",
            "",
        ]
        if not rows:
            lines.append("- (no indexed entries yet)")
        else:
            for r in rows:
                lines.append(
                    f"- [{r['kind'].upper()} `{r['project']}/{r['record_id']}`] ({r['status']}): "
                    f"{r['title']} -> `../{r['drive_path']}`"
                )
        return "\n".join(lines) + "\n"
