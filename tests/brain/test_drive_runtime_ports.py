"""Composition exposes Drive ingest and transfer services per profile."""
from __future__ import annotations

from pathlib import Path

from quad_brain.drive_ingest import DriveIngestor, TransferManager
from quad_brain.ui.composition import compose_profile


def test_drive_ingest_and_transfer_ports_are_profile_scoped(tmp_path: Path) -> None:
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    composed = compose_profile(
        profile_dir / "profile.sqlite3",
        enable_live_actions=True,
        drive_root=tmp_path / "QUAD",
    )

    assert isinstance(composed.ports["drive_ingestor"], DriveIngestor)
    assert isinstance(composed.ports["transfer_manager"], TransferManager)
    assert composed.ports["drive_ingestor"].db_path == profile_dir / "drive_ingest.sqlite3"
    assert composed.ports["transfer_manager"].db_path == profile_dir / "drive_transfers.sqlite3"
    assert composed.ports["transfer_manager"].profile_dir == profile_dir


def test_drive_ingest_and_transfer_ports_are_absent_without_drive(tmp_path: Path) -> None:
    composed = compose_profile(tmp_path / "profile.sqlite3", enable_live_actions=True)

    assert composed.ports["drive"] is None
    assert composed.ports["drive_ingestor"] is None
    assert composed.ports["transfer_manager"] is None
