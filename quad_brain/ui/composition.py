"""Fail-closed composition for the persistent QUAD Brain Runtime profile (E4).

Pure event domains (``decide`` / ``reduce``) are registered on ``Runtime``.
I/O ports (Drive, ArtifactStore, ChatPort, LocalSessionPort) are bound separately
so a persisted profile opens cleanly without Drive while visibly reporting
Drive-dependent blocks when Drive is absent.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module, util
from pathlib import Path
from typing import Any, Mapping


DOMAIN_MODULES: dict[str, str] = {
    "control": "quad_brain.control",
    "sessions": "quad_brain.sessions",
    "signals": "quad_brain.signals",
    "scheduling": "quad_brain.scheduling",
    "research": "quad_brain.research",
    "knowledge": "quad_brain.knowledge",
    "artifacts": "quad_brain.artifacts",
    "supervision": "quad_brain.supervision",
    "expertise": "quad_brain.expertise",
    "learning": "quad_brain.learning",
    "dispatch": "quad_brain.dispatch",
    "legacy": "quad_brain.legacy",
    "evaluation": "quad_brain.evaluation",
}
ADAPTER_PACKAGE = "quad_brain.adapters"


class CompositionIncomplete(RuntimeError):
    """The owner panel cannot safely compose a persistent Runtime yet."""


@dataclass
class ComposedProfile:
    """Persistent Runtime paired with separately bound I/O ports."""

    runtime: Any
    available_domains: frozenset[str]
    ports: dict[str, Any]
    port_status: dict[str, dict[str, Any]]


def _exists(module_name: str) -> bool:
    try:
        return util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def compose_profile(
    profile_db: str | Path,
    *,
    enable_live_actions: bool = False,
    drive_root: str | Path | None = None,
    artifact_root: str | Path | None = None,
    domain_modules: Mapping[str, str] | None = None,
    clock: Any = None,
) -> ComposedProfile:
    """Compose Runtime with pure event domains and bind I/O ports separately (E4)."""
    selected = dict(DOMAIN_MODULES if domain_modules is None else domain_modules)
    missing = [name for name in ("quad_brain.runtime", *selected.values(), ADAPTER_PACKAGE) if not _exists(name)]
    if missing:
        raise CompositionIncomplete("persistent composition is incomplete: " + ", ".join(missing))
    if not enable_live_actions:
        raise PermissionError("persistent actions require the explicit --enable-live-actions flag")
    modules = {domain: import_module(module_name) for domain, module_name in selected.items()}
    invalid = [
        name for name, module in modules.items()
        if not callable(getattr(module, "decide", None)) or not callable(getattr(module, "reduce", None))
    ]
    if invalid:
        raise CompositionIncomplete("domain protocol is incomplete for: " + ", ".join(invalid))
    runtime_module = import_module("quad_brain.runtime")
    runtime_type = getattr(runtime_module, "Runtime", None)
    if runtime_type is None:
        raise CompositionIncomplete("quad_brain.runtime.Runtime is missing")
    db_path = Path(profile_db)
    runtime = runtime_type(db_path, modules, clock=clock)

    ports: dict[str, Any] = {}
    port_status: dict[str, dict[str, Any]] = {}

    art_module = import_module("quad_brain.artifacts")
    art_dir = Path(artifact_root) if artifact_root is not None else db_path.parent / "artifacts"
    ports["artifact_store"] = art_module.ArtifactStore(art_dir)
    port_status["artifact_store"] = {"configured": True, "root": str(art_dir)}

    effective_drive_root = drive_root
    drive_cfg_path = db_path.parent / "drive.json"
    if effective_drive_root is None and drive_cfg_path.is_file():
        try:
            import json as _json
            cfg = _json.loads(drive_cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and isinstance(cfg.get("root"), str) and cfg["root"].strip():
                effective_drive_root = cfg["root"].strip()
        except (OSError, ValueError):
            pass

    if effective_drive_root is not None:
        drive_module = import_module("quad_brain.drive")
        ingest_module = import_module("quad_brain.drive_ingest")
        mount_mode = "direct"
        try:
            folder_drive = drive_module.FolderDrive(Path(effective_drive_root))
        except PermissionError as exc:
            if "reparse" in str(exc).lower():
                folder_drive = drive_module.FolderDrive(Path(effective_drive_root), allow_cloud_mount_root=True)
                mount_mode = "cloud_mount_root"
            else:
                raise
        importer = drive_module.DriveImporter(
            folder_drive,
            ports["artifact_store"],
            db_path.parent / "drive_progress.sqlite3",
        )
        try:
            probe_res = folder_drive.local_write_probe()
        except OSError as exc:
            probe_res = {"local_write_ok": False, "cloud_verified": False, "error": str(exc)[:300]}
        ports["drive"] = folder_drive
        ports["drive_importer"] = importer
        # Keep legacy watched-folder ingestion and authorized transfer state in
        # profile-scoped databases. Drive content itself never grants authority:
        # callers must treat parsed messages/transfer requests as unverified data
        # and require an owner-authenticated action before creating a transfer.
        ports["drive_ingestor"] = ingest_module.DriveIngestor(
            db_path.parent / "drive_ingest.sqlite3", clock=clock,
        )
        ports["transfer_manager"] = ingest_module.TransferManager(
            db_path.parent / "drive_transfers.sqlite3", db_path.parent, clock=clock,
        )
        memory_module = import_module("quad_brain.drive_memory")
        library_module = import_module("quad_brain.library")
        # Publication receipts and search indexes belong to this specific Drive root.
        memory_db = db_path.parent / f"drive-memory-{folder_drive.root_id.removeprefix('sha256:')}.sqlite3"
        ports["drive_memory"] = memory_module.DriveMemoryPublisher(memory_db, clock=clock)
        ports["drive_library"] = library_module.CrossProjectLibrary(memory_db, clock=clock)
        port_status["drive"] = {
            "configured": True,
            "root": str(folder_drive.root),
            "root_id": folder_drive.root_id,
            "mount_mode": mount_mode,
            "local_write_test": probe_res,
            "quota": folder_drive.quota_telemetry(),
        }
    else:
        ports["drive"] = None
        ports["drive_importer"] = None
        ports["drive_ingestor"] = None
        ports["transfer_manager"] = None
        port_status["drive"] = {
            "configured": False,
            "blocked_reason": "Drive klasörü yapılandırılmadı; Drive gerektiren işler bekliyor.",
        }

    return ComposedProfile(
        runtime=runtime,
        available_domains=frozenset(modules),
        ports=ports,
        port_status=port_status,
    )


def compose_runtime(
    profile_db: str | Path,
    *,
    enable_live_actions: bool = False,
    drive_root: str | Path | None = None,
    artifact_root: str | Path | None = None,
    domain_modules: Mapping[str, str] | None = None,
) -> tuple[Any, frozenset[str]]:
    """Construct Runtime only after every planned domain and adapter package is present."""
    composed = compose_profile(
        profile_db,
        enable_live_actions=enable_live_actions,
        drive_root=drive_root,
        artifact_root=artifact_root,
        domain_modules=domain_modules,
    )
    return composed.runtime, composed.available_domains
