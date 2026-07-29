from __future__ import annotations

import sys
from pathlib import Path

import pytest

from transfer_hub.runtime.credential_guard import (
    CredentialGuard,
    CredentialSource,
    SnapshotIntegrityError,
    SnapshotLocationError,
)


class ReversibleProtector:
    """Portable test double; production uses current-user Windows DPAPI."""

    def protect(self, value: bytes) -> bytes:
        return b"protected:" + value[::-1]

    def unprotect(self, value: bytes) -> bytes:
        if not value.startswith(b"protected:"):
            raise ValueError("invalid protected payload")
        return value.removeprefix(b"protected:")[::-1]


def test_inventory_contains_only_metadata_and_fingerprints(
    tmp_path: Path,
) -> None:
    secret = "credential-value-that-must-never-be-reported"
    credential_file = tmp_path / "credentials.json"
    credential_file.write_text(secret, encoding="utf-8")
    guard = CredentialGuard(
        repository_root=tmp_path / "repository",
        sources=(
            CredentialSource(name="file-credential", path=credential_file),
            CredentialSource(
                name="credential-manager-entry",
                secret_loader=lambda: secret,
            ),
        ),
        protector=ReversibleProtector(),
    )

    inventory = guard.inventory()

    assert all(entry.status == "present" for entry in inventory.entries)
    assert all(len(entry.sha256) == 64 for entry in inventory.entries)
    assert secret not in repr(inventory)
    assert str(credential_file) not in repr(inventory)


def test_snapshot_is_encrypted_outside_repository_and_verifiable(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    credential_file = tmp_path / "credential.bin"
    secret = b"plain-secret-bytes"
    credential_file.write_bytes(secret)
    guard = CredentialGuard(
        repository_root=repository,
        sources=(
            CredentialSource(name="api-key-file", path=credential_file),
        ),
        protector=ReversibleProtector(),
    )

    receipt = guard.create_snapshot(tmp_path / "backups")

    assert receipt.path.is_file()
    assert secret not in receipt.path.read_bytes()
    verification = guard.verify_snapshot(receipt.path)
    assert verification.valid is True
    assert verification.matches_current is True
    assert verification.entry_count == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI only")
def test_default_protector_round_trips_with_current_user_dpapi(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    source = tmp_path / "credential"
    source.write_bytes(b"synthetic-test-credential")
    guard = CredentialGuard(
        repository_root=repository,
        sources=(CredentialSource(name="api-key", path=source),),
    )

    receipt = guard.create_snapshot(tmp_path / "backups")

    assert guard.verify_snapshot(receipt.path).valid is True


def test_snapshot_refuses_any_target_inside_repository(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    source = tmp_path / "credential"
    source.write_bytes(b"secret")
    guard = CredentialGuard(
        repository_root=repository,
        sources=(CredentialSource(name="api-key", path=source),),
        protector=ReversibleProtector(),
    )

    with pytest.raises(SnapshotLocationError):
        guard.create_snapshot(repository / "backups")

    assert not (repository / "backups").exists()


def test_snapshot_verification_detects_current_source_changes(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    source = tmp_path / "credential"
    source.write_bytes(b"first-secret")
    guard = CredentialGuard(
        repository_root=repository,
        sources=(CredentialSource(name="api-key", path=source),),
        protector=ReversibleProtector(),
    )
    receipt = guard.create_snapshot(tmp_path / "backups")

    source.write_bytes(b"changed-secret")

    verification = guard.verify_snapshot(receipt.path)
    assert verification.valid is True
    assert verification.matches_current is False
    assert verification.mismatches == ("api-key",)


def test_restore_snapshot_recovers_files_and_opaque_credentials(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    credential_file = tmp_path / "credential"
    credential_file.write_bytes(b"original-file-secret")
    opaque = {"value": b"original-opaque-secret"}
    guard = CredentialGuard(
        repository_root=repository,
        sources=(
            CredentialSource(name="file", path=credential_file),
            CredentialSource(
                name="opaque",
                secret_loader=lambda: opaque["value"],
                secret_saver=lambda value: opaque.__setitem__(
                    "value", bytes(value)
                ),
            ),
        ),
        protector=ReversibleProtector(),
    )
    receipt = guard.create_snapshot(tmp_path / "backups")
    credential_file.write_bytes(b"changed")
    opaque["value"] = b"changed"

    restored = guard.restore_snapshot(receipt.path)

    assert restored.matches_current is True
    assert restored.restored_entries == ("file", "opaque")
    assert credential_file.read_bytes() == b"original-file-secret"
    assert opaque["value"] == b"original-opaque-secret"
    assert not list(tmp_path.rglob("*.transfer-hub-restore-*.tmp"))


def test_snapshot_verification_rejects_tampering(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    source = tmp_path / "credential"
    source.write_bytes(b"secret")
    guard = CredentialGuard(
        repository_root=repository,
        sources=(CredentialSource(name="api-key", path=source),),
        protector=ReversibleProtector(),
    )
    receipt = guard.create_snapshot(tmp_path / "backups")
    receipt.path.write_bytes(receipt.path.read_bytes() + b"tampered")

    with pytest.raises(SnapshotIntegrityError):
        guard.verify_snapshot(receipt.path)


def test_backend_errors_do_not_expose_secret_exception_messages(
    tmp_path: Path,
) -> None:
    secret = "secret-returned-by-provider-error"

    def failed_loader():
        raise RuntimeError(secret)

    guard = CredentialGuard(
        repository_root=tmp_path / "repository",
        sources=(
            CredentialSource(
                name="keyring-entry",
                secret_loader=failed_loader,
            ),
        ),
        protector=ReversibleProtector(),
    )

    inventory = guard.inventory()

    assert inventory.entries[0].status == "unreadable"
    assert secret not in repr(inventory)
