"""Project-scoped, append-only maintenance reports from authenticated QUAD turns."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from .plain import _fence_match, _is_closing_fence


def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]


class MaintenanceBoard:
    def __init__(self, root: Path):
        self.root = root

    def _folder(self, project):
        base = self.root.resolve(strict=True) / "kayitlar"
        folder = base / fingerprint(project)
        if base.resolve() != base or folder.resolve() != folder:
            raise ValueError("Linked maintenance directory")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @staticmethod
    def _write(folder, key, record):
        path = folder / (key + ".json")
        if path.exists():
            return
        data = (json.dumps(record, ensure_ascii=False, indent=2)+"\n").encode()
        with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".partial") as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            if os.name == "nt":
                os.rename(tmp_path,path)
            else:
                os.link(tmp_path,path)
        except FileExistsError:
            pass
        finally:
            tmp_path.unlink(missing_ok=True)

    def record(self, project, actor, generation, delivery, source_sha, body):
        # Only the engine supplies provenance. Examples inside fenced or quoted material are ignored.
        folder = None
        fence = None
        saved = []
        for line in body.splitlines():
            if fence:
                if _is_closing_fence(line, *fence):
                    fence = None
                continue
            mark = _fence_match(line)
            if mark:
                fence = (mark[0],mark[1])
                continue
            match = re.fullmatch(r"QUAD-(ISSUE|FIX|CHECK): (.{1,1600})",line)
            if not match or len(saved) == 3:
                continue
            kind = match[1]
            parts = [x.strip() for x in match[2].split(" :: ")]
            if len(parts) != 3 or not all(parts):
                continue
            folder = folder or self._folder(project)
            entry = {"project":project,"author":actor,"generation":generation,"delivery_id":delivery,
                     "reply_sha256":source_sha,"kind":kind}
            if kind == "ISSUE":
                issue = "issue-" + fingerprint(project,delivery,parts)
                key = issue
                entry.update(observation=parts[0],proposed_fix=parts[1],verification_plan=parts[2])
            else:
                issue = parts[0]
                if not re.fullmatch(r"issue-[a-f0-9]{24}",issue):
                    continue
                origin = folder / (issue + ".json")
                if not origin.is_file() or origin.is_symlink():
                    continue
                key = kind.lower() + "-" + fingerprint(project,delivery,issue,parts)
                entry.update(change_or_check=parts[1],reported_evidence=parts[2])
                if kind == "CHECK":
                    entry["independent_of_reporter"] = json.loads(origin.read_text(encoding="utf-8"))["author"] != actor
                    fixers = {row["author"] for path in folder.glob("fix-*.json") if not path.is_symlink()
                              for row in (json.loads(path.read_text(encoding="utf-8")),)
                              if row.get("issue_id") == issue}
                    entry["independent_of_fix_authors"] = bool(fixers) and actor not in fixers
                    entry["evidence_status"] = "agent_reported"
            entry["issue_id"] = issue
            self._write(folder,key,entry)
            saved.append(key)
        return saved

    def publish_incidents(self, project, incidents):
        if not incidents:
            return
        folder = self._folder(project)
        for key, row in incidents.items():
            observed = {k: row.get(k) for k in ("id","issue_kind","severity","summary","status","attempts","history")}
            if row.get("status") == "resolved":
                observed["resolution_evidence"] = "condition_cleared" if not row.get("attempts") else "recovery_observed"
                observed["independent_patch_verification"] = False
            version = "incident-" + fingerprint(project,key,observed)
            self._write(folder, version, {"kind":"engine_incident","project":project,**observed})

    def recent(self, project):
        folder = self._folder(project)
        files = sorted(folder.glob("issue-*.json"),key=lambda p:p.stat().st_mtime,reverse=True)[:4]
        return [p.stem for p in files if not p.is_symlink()]
