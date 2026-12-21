"""Resolve the shared shelf once, before the scene configurations are built."""

import logging
import os
import re
from concurrent.futures import Future, TimeoutError
from pathlib import Path

_SHELF = "Collected_speedrack_shape/speedrack_shape.usd"
_REMOTE_USD = f"omniverse://192.168.0.13/Library/Shelf/Arena/{_SHELF}"
_LOCAL_USD = Path(__file__).resolve().parent / "data" / _SHELF
_TIMEOUT_S = 5.0


def _resolve(value):
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", value):
        return value.rstrip("/")
    return str(Path(value).expanduser().resolve())


def _configured_shelf():
    override = os.environ.get("INSPIRE_SWEEP_SHELF_USD_PATH") or os.environ.get("SWEEP_POLICY_SHELF_USD_PATH")
    if override:
        return _resolve(override)
    root = os.environ.get("INSPIRE_SWEEP_ASSET_ROOT") or os.environ.get("SWEEP_POLICY_ASSET_ROOT")
    return f"{_resolve(root)}/Arena/{_SHELF}" if root else _REMOTE_USD


def _remote_shelf_available():
    # Read the small root layer to check access with Kit's own Nucleus credentials.
    # A blocking read can leave an isolated PC waiting for the full client timeout.
    try:
        import omni.client

        readable = Future()

        def on_read(result, _version, content):
            readable.set_result(result == omni.client.Result.OK and bool(content))

        request = omni.client.read_file_with_callback(_REMOTE_USD, on_read)
    except (ImportError, OSError, RuntimeError):
        return False
    try:
        return readable.result(timeout=_TIMEOUT_S)
    except TimeoutError:
        request.stop()
        return False


def shelf_usd_path():
    # Only the lab shelf has a matching local copy. Respect custom assets.
    path = _configured_shelf()
    if path != _REMOTE_USD or _remote_shelf_available():
        return path

    # A checkout without Git LFS contains a text pointer at the same path.
    if not _LOCAL_USD.is_file() or not _LOCAL_USD.read_bytes().startswith(b"PXR-USDC"):
        raise FileNotFoundError(
            f"Cannot read {_REMOTE_USD} and no usable shelf was found at {_LOCAL_USD}. "
            "Run 'git lfs pull' in the repository before training offline."
        )
    logging.getLogger(__name__).warning("Omniverse shelf unavailable. Using %s", _LOCAL_USD)
    return str(_LOCAL_USD)


SHELF_USD_PATH = shelf_usd_path()
