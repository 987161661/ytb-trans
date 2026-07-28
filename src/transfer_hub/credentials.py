from __future__ import annotations

import base64
import ctypes
import getpass
import json
import sys
from ctypes import wintypes
from pathlib import Path


SERVICE = "youtube-bilibili-transfer-hub"
YOUTUBE_CREDENTIAL = "youtube:data-api"
SEEDREAM_CREDENTIAL = "seedream:byteplus:ark"
_CREDENTIAL_FILE = (
    Path(__file__).resolve().parents[2] / "data" / "credentials.dpapi.json"
)


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_ulong),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


class _CredentialW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


def _credential_target(name: str) -> str:
    return f"{SERVICE}:{name}"


def _credential_manager_get(name: str) -> str:
    if sys.platform != "win32":
        return ""
    credential = ctypes.POINTER(_CredentialW)()
    read = ctypes.windll.advapi32.CredReadW
    read.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.POINTER(_CredentialW)),
    ]
    read.restype = wintypes.BOOL
    if not read(_credential_target(name), 1, 0, ctypes.byref(credential)):
        return ""
    try:
        raw = ctypes.string_at(
            credential.contents.CredentialBlob,
            credential.contents.CredentialBlobSize,
        )
        return raw.decode("utf-16-le")
    except (UnicodeError, ValueError):
        return ""
    finally:
        ctypes.windll.advapi32.CredFree(credential)


def _credential_manager_set(name: str, secret: str) -> bool:
    if sys.platform != "win32":
        return False
    raw = secret.encode("utf-16-le")
    blob = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    target = _credential_target(name)
    username = SERVICE
    credential = _CredentialW(
        0,
        1,
        target,
        None,
        wintypes.FILETIME(),
        len(raw),
        ctypes.cast(blob, ctypes.POINTER(ctypes.c_ubyte)),
        2,
        0,
        None,
        None,
        username,
    )
    write = ctypes.windll.advapi32.CredWriteW
    write.argtypes = [ctypes.POINTER(_CredentialW), wintypes.DWORD]
    write.restype = wintypes.BOOL
    return bool(write(ctypes.byref(credential), 0))


def _credential_manager_delete(name: str) -> bool:
    if sys.platform != "win32":
        return False
    delete = ctypes.windll.advapi32.CredDeleteW
    delete.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    delete.restype = wintypes.BOOL
    return bool(delete(_credential_target(name), 1, 0))


def _dpapi(
    value: bytes, *, protect: bool, local_machine: bool = False
) -> bytes:
    if sys.platform != "win32":
        raise RuntimeError("DPAPI credential fallback is only available on Windows")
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
    description = "YouTube Bilibili Transfer Hub" if protect else None
    flags = 0x1 | (0x4 if protect and local_machine else 0)
    succeeded = action(
        ctypes.byref(source_blob),
        description,
        None,
        None,
        None,
        flags,
        ctypes.byref(result_blob),
    )
    if not succeeded:
        raise ctypes.WinError()
    try:
        return ctypes.string_at(result_blob.pbData, result_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(result_blob.pbData)


def _fallback_credentials() -> dict[str, str]:
    try:
        payload = json.loads(_CREDENTIAL_FILE.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _fallback_get(name: str) -> str:
    encoded = _fallback_credentials().get(name, "")
    if not encoded:
        return ""
    try:
        if encoded.startswith("machine:"):
            encoded = encoded.removeprefix("machine:")
        encrypted = base64.b64decode(encoded, validate=True)
        return _dpapi(encrypted, protect=False).decode("utf-8")
    except (OSError, ValueError, UnicodeError, RuntimeError):
        return ""


def _fallback_set(name: str, secret: str) -> None:
    payload = _fallback_credentials()
    encrypted = _dpapi(
        secret.encode("utf-8"), protect=True, local_machine=True
    )
    payload[name] = "machine:" + base64.b64encode(encrypted).decode("ascii")
    _CREDENTIAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = _CREDENTIAL_FILE.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(_CREDENTIAL_FILE)


def _fallback_delete(name: str) -> bool:
    payload = _fallback_credentials()
    existed = name in payload
    payload.pop(name, None)
    if payload:
        _CREDENTIAL_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    elif _CREDENTIAL_FILE.exists():
        _CREDENTIAL_FILE.unlink()
    return existed


def _get_password(name: str) -> str:
    try:
        import keyring

        secret = keyring.get_password(SERVICE, name) or ""
        if secret:
            return secret
    except Exception:
        pass
    try:
        secret = _credential_manager_get(name)
        if secret:
            return secret
    except Exception:
        pass
    return _fallback_get(name)


def _set_password(name: str, secret: str) -> str:
    try:
        import keyring

        keyring.set_password(SERVICE, name, secret)
        return "keyring"
    except Exception:
        try:
            if _credential_manager_set(name, secret):
                return "windows-credential-manager"
        except Exception:
            pass
        _fallback_set(name, secret)
        return "windows-dpapi-machine"


def _delete_password(name: str) -> bool:
    deleted = False
    try:
        import keyring

        try:
            keyring.delete_password(SERVICE, name)
            deleted = True
        except keyring.errors.PasswordDeleteError:
            pass
    except Exception:
        pass
    try:
        deleted = _credential_manager_delete(name) or deleted
    except Exception:
        pass
    return _fallback_delete(name) or deleted


def credential_name(region: str, product: str) -> str:
    return f"minimax:{region}:{product}"


def get_minimax_key(region: str, product: str) -> str:
    return _get_password(credential_name(region, product))


def save_minimax_key(
    region: str, product: str, secret: str | None = None
) -> dict[str, str | bool]:
    value = (
        secret
        if secret is not None
        else getpass.getpass("MiniMax API Key（输入不会显示）: ")
    ).strip()
    if not value:
        raise ValueError("empty key was not saved")
    storage = _set_password(credential_name(region, product), value)
    return {
        "saved": True,
        "region": region,
        "credential_product": product,
        "key_hint": f"••••{value[-4:]}",
        "storage": storage,
    }


def delete_minimax_key(region: str, product: str) -> dict[str, str | bool]:
    if not _delete_password(credential_name(region, product)):
        return {"deleted": False, "reason": "credential not found"}
    return {"deleted": True, "region": region, "credential_product": product}


def get_youtube_key() -> str:
    return _get_password(YOUTUBE_CREDENTIAL)


def save_youtube_key(secret: str | None = None) -> dict[str, str | bool]:
    value = (
        secret
        if secret is not None
        else getpass.getpass("YouTube Data API Key（输入不会显示）: ")
    ).strip()
    if not value:
        raise ValueError("empty key was not saved")
    storage = _set_password(YOUTUBE_CREDENTIAL, value)
    return {
        "saved": True,
        "key_hint": f"••••{value[-4:]}",
        "storage": storage,
    }


def delete_youtube_key() -> dict[str, str | bool]:
    if not _delete_password(YOUTUBE_CREDENTIAL):
        return {"deleted": False, "reason": "credential not found"}
    return {"deleted": True}


def get_seedream_key() -> str:
    return _get_password(SEEDREAM_CREDENTIAL)


def save_seedream_key(secret: str | None = None) -> dict[str, str | bool]:
    value = (
        secret
        if secret is not None
        else getpass.getpass(
            "Seedream/BytePlus ARK API Key（输入不会显示）: "
        )
    ).strip()
    if not value:
        raise ValueError("empty key was not saved")
    storage = _set_password(SEEDREAM_CREDENTIAL, value)
    return {
        "saved": True,
        "key_hint": f"••••{value[-4:]}",
        "storage": storage,
    }


def delete_seedream_key() -> dict[str, str | bool]:
    if not _delete_password(SEEDREAM_CREDENTIAL):
        return {"deleted": False, "reason": "credential not found"}
    return {"deleted": True}
