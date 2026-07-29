from __future__ import annotations

import ctypes
import getpass
import hashlib
import io
import json
import os
import stat
import struct
import subprocess
import sys
import uuid
import zipfile
from ctypes import wintypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol


_SNAPSHOT_MAGIC = b"THCRED1\0"
_ENVELOPE_HEADER_SIZE = len(_SNAPSHOT_MAGIC) + 8 + 32


class CredentialGuardError(RuntimeError):
    pass


class SnapshotLocationError(CredentialGuardError):
    pass


class SnapshotSourceError(CredentialGuardError):
    pass


class SnapshotIntegrityError(CredentialGuardError):
    pass


class DataProtector(Protocol):
    def protect(self, value: bytes) -> bytes:
        ...

    def unprotect(self, value: bytes) -> bytes:
        ...


@dataclass(frozen=True, slots=True)
class CredentialSource:
    """A credential location or opaque loader; its value is never represented."""

    name: str
    path: Path | None = None
    secret_loader: Callable[[], str | bytes | None] | None = field(
        default=None, repr=False, compare=False
    )
    secret_saver: Callable[[bytes], None] | None = field(
        default=None, repr=False, compare=False
    )
    required: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("credential source name must not be empty")
        if (self.path is None) == (self.secret_loader is None):
            raise ValueError(
                "credential source requires exactly one path or secret loader"
            )
        if self.path is not None and self.secret_saver is not None:
            raise ValueError("path credential sources cannot define secret_saver")


@dataclass(frozen=True, slots=True)
class CredentialInventoryEntry:
    name: str
    kind: str
    status: str
    sha256: str
    size: int
    file_count: int
    modified_ns: int
    required: bool


@dataclass(frozen=True, slots=True)
class CredentialInventory:
    generated_at: str
    entries: tuple[CredentialInventoryEntry, ...]

    @property
    def ready(self) -> bool:
        return all(
            not entry.required or entry.status == "present"
            for entry in self.entries
        )


@dataclass(frozen=True, slots=True)
class SnapshotReceipt:
    snapshot_id: str
    path: Path
    created_at: str
    entry_count: int
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class SnapshotVerification:
    snapshot_id: str
    valid: bool
    matches_current: bool
    mismatches: tuple[str, ...]
    entry_count: int
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class SnapshotRestoreReceipt:
    snapshot_id: str
    restored_entries: tuple[str, ...]
    matches_current: bool
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class _CollectedMember:
    relative_name: str
    data: bytes = field(repr=False)
    modified_ns: int = 0


@dataclass(frozen=True, slots=True)
class _CollectedSource:
    entry: CredentialInventoryEntry
    members: tuple[_CollectedMember, ...] = field(repr=False)
    original_path: str = field(default="", repr=False)


class CredentialGuard:
    """Create and verify encrypted, repository-external credential snapshots."""

    def __init__(
        self,
        *,
        repository_root: Path,
        sources: tuple[CredentialSource, ...],
        protector: DataProtector | None = None,
    ) -> None:
        names = tuple(source.name for source in sources)
        if len(set(names)) != len(names):
            raise ValueError("credential source names must be unique")
        self._repository_root = repository_root.resolve()
        self._sources = sources
        self._uses_windows_dpapi = protector is None
        self._protector = protector or WindowsDPAPIProtector()

    def inventory(self) -> CredentialInventory:
        entries = tuple(self._collect(source).entry for source in self._sources)
        return CredentialInventory(
            generated_at=_utc_now(),
            entries=entries,
        )

    def create_snapshot(self, destination: Path) -> SnapshotReceipt:
        destination = destination.resolve()
        self._require_outside_repository(destination)
        if destination.exists() and not destination.is_dir():
            raise SnapshotLocationError(
                "credential snapshot destination must be a directory"
            )

        collected = tuple(self._collect(source) for source in self._sources)
        unavailable = tuple(
            item.entry.name
            for item in collected
            if item.entry.required and item.entry.status != "present"
        )
        if unavailable:
            raise SnapshotSourceError(
                "required credential sources are unavailable: "
                + ", ".join(unavailable)
            )

        snapshot_id = str(uuid.uuid4())
        created_at = _utc_now()
        archive, manifest_sha256 = _build_archive(
            snapshot_id=snapshot_id,
            created_at=created_at,
            collected=collected,
        )
        try:
            protected = self._protector.protect(archive)
        except Exception as exc:
            raise CredentialGuardError(
                "credential snapshot encryption failed"
            ) from exc
        envelope = (
            _SNAPSHOT_MAGIC
            + struct.pack(">Q", len(protected))
            + hashlib.sha256(protected).digest()
            + protected
        )

        destination.mkdir(parents=True, exist_ok=True)
        snapshot_directory = destination / (
            f"{created_at[:10]}-{snapshot_id}"
        )
        snapshot_directory.mkdir()
        _make_private(
            snapshot_directory, enforce_acl=self._uses_windows_dpapi
        )
        output = snapshot_directory / "credentials.dpapi"
        temporary = output.with_suffix(".tmp")
        try:
            temporary.write_bytes(envelope)
            _make_private(temporary, enforce_acl=self._uses_windows_dpapi)
            temporary.replace(output)
            _make_private(output, enforce_acl=self._uses_windows_dpapi)
        except OSError as exc:
            raise CredentialGuardError(
                "credential snapshot could not be written"
            ) from exc
        return SnapshotReceipt(
            snapshot_id=snapshot_id,
            path=output,
            created_at=created_at,
            entry_count=len(collected),
            manifest_sha256=manifest_sha256,
        )

    def verify_snapshot(self, snapshot: Path) -> SnapshotVerification:
        snapshot = snapshot.resolve()
        self._require_outside_repository(snapshot)
        try:
            envelope = snapshot.read_bytes()
            protected = _unpack_envelope(envelope)
            archive = self._protector.unprotect(protected)
            payload, manifest_bytes = _verify_archive(archive)
        except SnapshotIntegrityError:
            raise
        except Exception as exc:
            raise SnapshotIntegrityError(
                "credential snapshot could not be decrypted or verified"
            ) from exc

        current = {
            entry.name: entry for entry in self.inventory().entries
        }
        stored_entries = payload.get("entries")
        if not isinstance(stored_entries, list):
            raise SnapshotIntegrityError(
                "credential snapshot manifest has no entries"
            )
        mismatches = tuple(
            sorted(
                str(item.get("name") or "")
                for item in stored_entries
                if not _matches_current(item, current)
            )
        )
        return SnapshotVerification(
            snapshot_id=str(payload["snapshot_id"]),
            valid=True,
            matches_current=not mismatches,
            mismatches=mismatches,
            entry_count=len(stored_entries),
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        )

    def restore_snapshot(self, snapshot: Path) -> SnapshotRestoreReceipt:
        """Restore only the explicitly configured sources from a snapshot."""
        snapshot = snapshot.resolve()
        self._require_outside_repository(snapshot)
        try:
            protected = _unpack_envelope(snapshot.read_bytes())
            archive = self._protector.unprotect(protected)
            payload, manifest_bytes, archived_members = _read_archive(archive)
        except SnapshotIntegrityError:
            raise
        except Exception as exc:
            raise SnapshotIntegrityError(
                "credential snapshot could not be decrypted or verified"
            ) from exc

        sources = {source.name: source for source in self._sources}
        current = {entry.name: entry for entry in self.inventory().entries}
        restored: list[str] = []
        entries = payload.get("entries")
        assert isinstance(entries, list)
        for entry in entries:
            assert isinstance(entry, dict)
            name = str(entry.get("name") or "")
            source = sources.get(name)
            if (
                source is None
                or str(entry.get("status")) != "present"
                or _matches_current(entry, current)
            ):
                continue
            members = archived_members.get(name, ())
            if source.secret_loader is not None:
                if source.secret_saver is None:
                    raise CredentialGuardError(
                        f"credential source has no restore saver: {name}"
                    )
                if len(members) != 1:
                    raise SnapshotIntegrityError(
                        "opaque credential snapshot payload is invalid"
                    )
                source.secret_saver(members[0].data)
            else:
                assert source.path is not None
                self._restore_path_source(source.path, entry, members)
            restored.append(name)

        verification = self.verify_snapshot(snapshot)
        if not verification.matches_current:
            raise SnapshotIntegrityError(
                "credential snapshot restore did not reproduce the inventory"
            )
        return SnapshotRestoreReceipt(
            snapshot_id=str(payload["snapshot_id"]),
            restored_entries=tuple(restored),
            matches_current=True,
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        )

    def _restore_path_source(
        self,
        destination: Path,
        entry: dict,
        members: tuple[_CollectedMember, ...],
    ) -> None:
        kind = str(entry.get("kind") or "")
        if kind == "file":
            if len(members) != 1:
                raise SnapshotIntegrityError(
                    "file credential snapshot payload is invalid"
                )
            self._atomic_restore_file(destination, members[0].data)
            return
        if kind != "directory":
            raise SnapshotIntegrityError(
                "path credential snapshot kind is invalid"
            )
        root = destination.resolve()
        root.mkdir(parents=True, exist_ok=True)
        _make_private(root, enforce_acl=self._uses_windows_dpapi)
        for member in members:
            target = (root / member.relative_name).resolve()
            if not target.is_relative_to(root):
                raise SnapshotIntegrityError(
                    "credential snapshot contains an unsafe path"
                )
            self._atomic_restore_file(target, member.data)

    def _atomic_restore_file(self, destination: Path, data: bytes) -> None:
        destination = destination.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.transfer-hub-restore-{uuid.uuid4().hex}.tmp"
        )
        try:
            temporary.write_bytes(data)
            _make_private(
                temporary, enforce_acl=self._uses_windows_dpapi
            )
            temporary.replace(destination)
            _make_private(
                destination, enforce_acl=self._uses_windows_dpapi
            )
        finally:
            if temporary.exists():
                temporary.unlink()

    def _require_outside_repository(self, target: Path) -> None:
        try:
            target.relative_to(self._repository_root)
        except ValueError:
            return
        raise SnapshotLocationError(
            "credential snapshots must be stored outside the repository"
        )

    def _collect(self, source: CredentialSource) -> _CollectedSource:
        try:
            if source.secret_loader is not None:
                return _collect_secret(source)
            assert source.path is not None
            return _collect_path(source)
        except SnapshotSourceError:
            return _unavailable_source(source, "unreadable")
        except Exception:
            # Exception strings from credential backends are intentionally not
            # propagated because some providers include returned values.
            return _unavailable_source(source, "unreadable")


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_ulong),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


class WindowsDPAPIProtector:
    """Current-user DPAPI protection; another Windows user cannot decrypt it."""

    def protect(self, value: bytes) -> bytes:
        return self._crypt(value, protect=True)

    def unprotect(self, value: bytes) -> bytes:
        return self._crypt(value, protect=False)

    def _crypt(self, value: bytes, *, protect: bool) -> bytes:
        if sys.platform != "win32":
            raise CredentialGuardError(
                "Windows DPAPI credential snapshots require Windows"
            )
        source = ctypes.create_string_buffer(value)
        source_blob = _DataBlob(
            len(value), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte))
        )
        result_blob = _DataBlob()
        action = (
            ctypes.windll.crypt32.CryptProtectData
            if protect
            else ctypes.windll.crypt32.CryptUnprotectData
        )
        description = "Transfer Hub credential backup" if protect else None
        succeeded = action(
            ctypes.byref(source_blob),
            description,
            None,
            None,
            None,
            0x1,
            ctypes.byref(result_blob),
        )
        if not succeeded:
            raise ctypes.WinError()
        try:
            return ctypes.string_at(result_blob.pbData, result_blob.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(result_blob.pbData)


def _collect_secret(source: CredentialSource) -> _CollectedSource:
    assert source.secret_loader is not None
    value = source.secret_loader()
    if value is None:
        return _unavailable_source(source, "missing")
    data = value.encode("utf-8") if isinstance(value, str) else bytes(value)
    if not data:
        return _unavailable_source(source, "missing")
    member = _CollectedMember(relative_name="secret", data=data)
    entry = CredentialInventoryEntry(
        name=source.name,
        kind="secret",
        status="present",
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
        file_count=1,
        modified_ns=0,
        required=source.required,
    )
    return _CollectedSource(entry=entry, members=(member,))


def _collect_path(source: CredentialSource) -> _CollectedSource:
    assert source.path is not None
    path = source.path
    if not path.exists():
        return _unavailable_source(source, "missing")
    if path.is_symlink():
        raise SnapshotSourceError(
            f"credential source is a symbolic link: {source.name}"
        )
    if path.is_file():
        data = path.read_bytes()
        stat_result = path.stat()
        member = _CollectedMember(
            relative_name=path.name,
            data=data,
            modified_ns=stat_result.st_mtime_ns,
        )
        entry = CredentialInventoryEntry(
            name=source.name,
            kind="file",
            status="present",
            sha256=hashlib.sha256(data).hexdigest(),
            size=len(data),
            file_count=1,
            modified_ns=stat_result.st_mtime_ns,
            required=source.required,
        )
        return _CollectedSource(
            entry=entry,
            members=(member,),
            original_path=str(path.resolve()),
        )
    if not path.is_dir():
        return _unavailable_source(source, "unreadable")

    members: list[_CollectedMember] = []
    for item in sorted(path.rglob("*"), key=lambda value: value.as_posix()):
        if item.is_symlink():
            raise SnapshotSourceError(
                f"credential directory contains a symbolic link: {source.name}"
            )
        if not item.is_file():
            continue
        stat_result = item.stat()
        members.append(
            _CollectedMember(
                relative_name=item.relative_to(path).as_posix(),
                data=item.read_bytes(),
                modified_ns=stat_result.st_mtime_ns,
            )
        )
    fingerprint = _directory_fingerprint(tuple(members))
    entry = CredentialInventoryEntry(
        name=source.name,
        kind="directory",
        status="present",
        sha256=fingerprint,
        size=sum(len(member.data) for member in members),
        file_count=len(members),
        modified_ns=max(
            (member.modified_ns for member in members),
            default=path.stat().st_mtime_ns,
        ),
        required=source.required,
    )
    return _CollectedSource(
        entry=entry,
        members=tuple(members),
        original_path=str(path.resolve()),
    )


def _unavailable_source(
    source: CredentialSource, status: str
) -> _CollectedSource:
    kind = "secret" if source.secret_loader is not None else "path"
    return _CollectedSource(
        entry=CredentialInventoryEntry(
            name=source.name,
            kind=kind,
            status=status,
            sha256="",
            size=0,
            file_count=0,
            modified_ns=0,
            required=source.required,
        ),
        members=(),
    )


def _directory_fingerprint(members: tuple[_CollectedMember, ...]) -> str:
    digest = hashlib.sha256()
    for member in members:
        digest.update(member.relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(member.data).digest())
        digest.update(struct.pack(">Q", len(member.data)))
    return digest.hexdigest()


def _build_archive(
    *,
    snapshot_id: str,
    created_at: str,
    collected: tuple[_CollectedSource, ...],
) -> tuple[bytes, str]:
    entries: list[dict[str, object]] = []
    archive_members: list[tuple[str, bytes]] = []
    for source_index, source in enumerate(collected):
        members: list[dict[str, object]] = []
        for member_index, member in enumerate(source.members):
            archive_name = f"data/{source_index}/{member_index}"
            archive_members.append((archive_name, member.data))
            members.append(
                {
                    "archive_name": archive_name,
                    "relative_name": member.relative_name,
                    "sha256": hashlib.sha256(member.data).hexdigest(),
                    "size": len(member.data),
                    "modified_ns": member.modified_ns,
                }
            )
        entry = source.entry
        entries.append(
            {
                "name": entry.name,
                "kind": entry.kind,
                "status": entry.status,
                "sha256": entry.sha256,
                "size": entry.size,
                "file_count": entry.file_count,
                "modified_ns": entry.modified_ns,
                "required": entry.required,
                "original_path": source.original_path,
                "members": members,
            }
        )
    manifest = {
        "schema_version": "credential-snapshot-v1",
        "snapshot_id": snapshot_id,
        "created_at": created_at,
        "entries": entries,
    }
    manifest_bytes = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("manifest.json", manifest_bytes)
        for archive_name, data in archive_members:
            archive.writestr(archive_name, data)
    return buffer.getvalue(), hashlib.sha256(manifest_bytes).hexdigest()


def _unpack_envelope(envelope: bytes) -> bytes:
    if len(envelope) < _ENVELOPE_HEADER_SIZE:
        raise SnapshotIntegrityError("credential snapshot envelope is truncated")
    if not envelope.startswith(_SNAPSHOT_MAGIC):
        raise SnapshotIntegrityError("credential snapshot format is not recognized")
    offset = len(_SNAPSHOT_MAGIC)
    expected_length = struct.unpack(">Q", envelope[offset : offset + 8])[0]
    expected_sha = envelope[offset + 8 : offset + 40]
    protected = envelope[offset + 40 :]
    if len(protected) != expected_length:
        raise SnapshotIntegrityError("credential snapshot length check failed")
    if hashlib.sha256(protected).digest() != expected_sha:
        raise SnapshotIntegrityError("credential snapshot integrity check failed")
    return protected


def _read_archive(
    archive_bytes: bytes,
) -> tuple[
    dict,
    bytes,
    dict[str, tuple[_CollectedMember, ...]],
]:
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise SnapshotIntegrityError(
                    "credential snapshot archive failed its checksum"
                )
            manifest_bytes = archive.read("manifest.json")
            payload = json.loads(manifest_bytes)
            if (
                not isinstance(payload, dict)
                or payload.get("schema_version") != "credential-snapshot-v1"
                or not payload.get("snapshot_id")
            ):
                raise SnapshotIntegrityError(
                    "credential snapshot manifest is invalid"
                )
            entries = payload.get("entries")
            if not isinstance(entries, list):
                raise SnapshotIntegrityError(
                    "credential snapshot manifest has no entries"
                )
            archived_members: dict[
                str, tuple[_CollectedMember, ...]
            ] = {}
            for entry in entries:
                if not isinstance(entry, dict):
                    raise SnapshotIntegrityError(
                        "credential snapshot entry is invalid"
                    )
                member_values: list[_CollectedMember] = []
                members = entry.get("members")
                if not isinstance(members, list):
                    raise SnapshotIntegrityError(
                        "credential snapshot member list is invalid"
                    )
                for member in members:
                    if not isinstance(member, dict):
                        raise SnapshotIntegrityError(
                            "credential snapshot member is invalid"
                        )
                    data = archive.read(str(member["archive_name"]))
                    if len(data) != int(member["size"]):
                        raise SnapshotIntegrityError(
                            "credential snapshot member size check failed"
                        )
                    if hashlib.sha256(data).hexdigest() != member["sha256"]:
                        raise SnapshotIntegrityError(
                            "credential snapshot member hash check failed"
                        )
                    member_values.append(
                        _CollectedMember(
                            relative_name=str(member["relative_name"]),
                            data=data,
                            modified_ns=int(member.get("modified_ns") or 0),
                        )
                    )
                expected = str(entry.get("sha256") or "")
                kind = str(entry.get("kind") or "")
                if str(entry.get("status")) == "present":
                    if kind == "directory":
                        actual = _directory_fingerprint(tuple(member_values))
                    elif len(member_values) == 1:
                        actual = hashlib.sha256(
                            member_values[0].data
                        ).hexdigest()
                    else:
                        raise SnapshotIntegrityError(
                            "credential snapshot has an invalid source payload"
                        )
                    if actual != expected:
                        raise SnapshotIntegrityError(
                            "credential snapshot source hash check failed"
                        )
                archived_members[str(entry.get("name") or "")] = tuple(
                    member_values
                )
            return payload, manifest_bytes, archived_members
    except SnapshotIntegrityError:
        raise
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise SnapshotIntegrityError(
            "credential snapshot archive is invalid"
        ) from exc


def _verify_archive(archive_bytes: bytes) -> tuple[dict, bytes]:
    payload, manifest_bytes, _members = _read_archive(archive_bytes)
    return payload, manifest_bytes


def _matches_current(
    stored: dict, current: dict[str, CredentialInventoryEntry]
) -> bool:
    name = str(stored.get("name") or "")
    item = current.get(name)
    if item is None:
        return False
    return (
        item.status == stored.get("status")
        and item.sha256 == stored.get("sha256")
        and item.size == stored.get("size")
        and item.file_count == stored.get("file_count")
    )


def _make_private(path: Path, *, enforce_acl: bool) -> None:
    mode = stat.S_IRUSR | stat.S_IWUSR
    if path.is_dir():
        mode |= stat.S_IXUSR
    os.chmod(path, mode)
    if not enforce_acl or sys.platform != "win32":
        return
    result = subprocess.run(
        [
            "icacls",
            str(path),
            "/inheritance:r",
            "/grant:r",
            f"{getpass.getuser()}:(F)",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if result.returncode != 0:
        raise CredentialGuardError(
            "credential snapshot ACL could not be restricted"
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
