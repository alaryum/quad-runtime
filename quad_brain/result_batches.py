"""Durable, disjoint review groups for locally collected Quadron files."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


MAX_GROUP_WAIT_SECONDS = 90


class ReviewNoLongerCurrent(Exception):
    """The control epoch, dispatch or registered generation changed before review commit."""


class ResultBatches:
    def __init__(self, profile: Path):
        self.profile = profile.resolve()
        self.path = profile.parent / "quadron-review-batches.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS batches (
                    project TEXT NOT NULL, id TEXT NOT NULL, reader TEXT NOT NULL, deliveries TEXT NOT NULL,
                    plan TEXT, decisions TEXT, PRIMARY KEY(project,id));
                CREATE TABLE IF NOT EXISTS members (
                    project TEXT NOT NULL, delivery TEXT NOT NULL, batch TEXT NOT NULL, PRIMARY KEY(project,delivery));
                CREATE TABLE IF NOT EXISTS replacements (
                    project TEXT NOT NULL, prior TEXT NOT NULL, successor TEXT NOT NULL, PRIMARY KEY(project,prior));
            """)

    def prepare(self, project, records, readers, *, finished=False, now=None, inactive=(), confirmed_unsent=(),
                completed_without_review=()):
        if not readers:
            return []
        now = now or datetime.now(timezone.utc)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            used = {r[0] for r in db.execute("SELECT delivery FROM members WHERE project=?", (project,))}
            pending = {r["delivery_id"]: r["collected_at"] for r in records if r["delivery_id"] not in used}
            waiting = sorted(pending, key=lambda delivery: (pending[delivery], delivery))
            load = Counter({who: n for who,n in db.execute(
                "SELECT reader,count(*) FROM batches WHERE project=? GROUP BY reader", (project,))})
            unreviewed = list(db.execute(
                "SELECT b.id,b.reader,b.deliveries FROM batches b WHERE b.project=? AND b.decisions IS NULL "
                "AND NOT EXISTS(SELECT 1 FROM replacements r WHERE r.project=b.project AND r.prior=b.id) ORDER BY b.rowid",
                (project,)))
            replaceable = set(confirmed_unsent) | set(completed_without_review)
            open_groups = [(key, reader, json.loads(raw)) for key, reader, raw in unreviewed
                           if key not in inactive and key not in replaceable]
            occupied = {reader for _, reader, _ in open_groups}
            # Keep the backlog unassigned until a reader is available. A locked reader
            # can hold only their current group while the others drain the backlog.
            available = [who for who in dict.fromkeys(readers) if who not in occupied]
            for prior, _, raw in unreviewed:
                if prior not in replaceable or prior in inactive:
                    continue
                tried = {r[0] for r in db.execute("SELECT reader FROM batches WHERE project=? AND deliveries=?",
                                                  (project, raw))}
                fresh = [who for who in available if who not in tried]
                if not fresh:
                    continue
                reader = min(fresh, key=load.__getitem__)
                key = "quad-result-" + hashlib.sha256(json.dumps([project, prior, reader]).encode()).hexdigest()[:32]
                db.execute("INSERT INTO batches(project,id,reader,deliveries) VALUES(?,?,?,?)",
                           (project, key, reader, raw))
                db.execute("INSERT INTO replacements VALUES(?,?,?)", (project, prior, key))
                db.execute("UPDATE members SET batch=? WHERE project=? AND batch=?", (key, project, prior))
                available.remove(reader)
                open_groups.append((key, reader, json.loads(raw)))
            while waiting and available:
                if len(waiting) < 3 and not finished:
                    try:
                        age = (now - datetime.fromisoformat(pending[waiting[0]])).total_seconds()
                    except (TypeError, ValueError):
                        break  # Old rows without a usable clock still flush on completion.
                    if age < MAX_GROUP_WAIT_SECONDS:
                        break
                # Leave 3+3 instead of 4+2, and 3+3+3 instead of 4+4+1.
                n = 3 if len(waiting) in (6, 9) else min(len(waiting), 4)
                group, waiting = waiting[:n], waiting[n:]
                key = "quad-result-" + hashlib.sha256(json.dumps([project, group]).encode()).hexdigest()[:32]
                reader = min(available, key=load.__getitem__)
                available.remove(reader)
                db.execute("INSERT INTO batches(project,id,reader,deliveries) VALUES(?,?,?,?)",
                           (project,key,reader,json.dumps(group)))
                db.executemany("INSERT INTO members VALUES(?,?,?)",[(project,d,key) for d in group])
                open_groups.append((key, reader, group))
            return open_groups

    def record(self, project, key, reader, body, *, validate_only=False, dispatch_guard=None):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            if dispatch_guard is not None:
                db.execute("ATTACH DATABASE ? AS runtime", (str(self.profile),))
            if not validate_only:
                db.execute("BEGIN IMMEDIATE")
            if dispatch_guard is not None:
                # Reserve both SQLite writers before inspecting the authority. Only the sidecar is
                # modified, so the decision is a single-database commit. STOP cannot pass this fence.
                epoch, delivery_id, generation = dispatch_guard
                states = {name: json.loads(raw) for name, raw in db.execute(
                    "SELECT domain,state_json FROM runtime.projections WHERE project=? "
                    "AND domain IN ('control','sessions','dispatch')", (project,))}
                control = states.get("control") or {}
                dispatch = (states.get("dispatch", {}).get("dispatches") or {}).get(delivery_id) or {}
                agent = (states.get("sessions", {}).get("agents") or {}).get(reader) or {}
                if (control.get("mode") != "running" or control.get("epoch") != epoch
                        or dispatch.get("status") != "open" or dispatch.get("agent_id") != reader
                        or agent.get("generation") != generation or dispatch.get("generation") != generation):
                    raise ReviewNoLongerCurrent("group review authority changed before decision commit")
            row = db.execute("SELECT reader,deliveries,plan,decisions FROM batches b WHERE project=? AND id=? "
                             "AND NOT EXISTS(SELECT 1 FROM replacements r WHERE r.project=b.project AND r.prior=b.id)",
                             (project,key)).fetchone()
            if not row or row[0] != reader:
                return False
            expected = set(json.loads(row[1]))
            plan = ""
            decisions = {}
            for line in body.splitlines():
                line = line.strip()
                if line.startswith("PLAN:"):
                    if plan or decisions:
                        return False
                    plan = line[5:].strip()
                elif line.startswith(("DONE ", "FOLLOWUP ")):
                    tag, _, value = line.partition(" ")
                    delivery, sep, note = value.partition(" :: ")
                    if not plan or not sep or delivery not in expected or delivery in decisions or not note.strip():
                        return False
                    decisions[delivery] = [tag,note.strip()]
            if not plan or set(decisions) != expected:
                return False
            if row[3] is not None:
                return row[2] == plan and json.loads(row[3]) == decisions
            if validate_only:
                return True
            db.execute("UPDATE batches SET plan=?,decisions=? WHERE project=? AND id=? AND decisions IS NULL",
                       (plan,json.dumps(decisions,ensure_ascii=False),project,key))
            return True

    def members(self, project, key, reader):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            row = db.execute("SELECT deliveries FROM batches b WHERE project=? AND id=? AND reader=? "
                             "AND NOT EXISTS(SELECT 1 FROM replacements r WHERE r.project=b.project AND r.prior=b.id)",
                             (project, key, reader)).fetchone()
        return json.loads(row[0]) if row else []
