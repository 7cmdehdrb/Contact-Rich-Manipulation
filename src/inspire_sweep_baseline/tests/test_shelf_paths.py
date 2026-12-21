"""Exercise the shared scene path without starting Kit or contacting Nucleus."""

import importlib.util
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import MODULE_ROOT


@pytest.fixture
def paths(monkeypatch):
    for prefix in ("INSPIRE_SWEEP", "SWEEP_POLICY"):
        for key in ("SHELF_USD_PATH", "ASSET_ROOT"):
            monkeypatch.delenv(f"{prefix}_{key}", raising=False)
    monkeypatch.setitem(sys.modules, "omni", None)
    spec = importlib.util.spec_from_file_location("shelf_paths", MODULE_ROOT / "assets/paths.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundled_shelf_and_materials(paths, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shelf = MODULE_ROOT / "assets/data/Collected_speedrack_shape/speedrack_shape.usd"
    assert paths.SHELF_USD_PATH == paths.shelf_usd_path() == str(shelf)
    materials = shelf.parent / "NVIDIA/Materials/Base"
    for name in ("Wood/Timber.mdl", "Wall_Board/Paper.mdl"):
        material = materials / name
        textures = re.findall(r'texture_2d\("([^"]+)"', material.read_text(encoding="utf-8"))
        assert len(textures) == 3
        for texture in textures:
            with (material.parent / texture).open("rb") as file:
                assert file.read(8) == b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def client(paths, monkeypatch):
    client = SimpleNamespace(Result=SimpleNamespace(OK="OK"), read_file_with_callback=Mock())
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(client=client))
    monkeypatch.setitem(sys.modules, "omni.client", client)
    return client


def test_remote_preferred_even_without_lfs(paths, client, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_LOCAL_USD", tmp_path / "missing.usd")
    client.read_file_with_callback.side_effect = lambda url, callback: callback("OK", "1", b"PXR-USDC")
    url = "omniverse://192.168.0.13/Library/Shelf/Arena/Collected_speedrack_shape/speedrack_shape.usd"
    assert paths.shelf_usd_path() == url
    assert client.read_file_with_callback.call_args.args[0] == url


def test_error_or_timeout_uses_local_copy(paths, client, monkeypatch):
    read = client.read_file_with_callback
    read.side_effect = lambda url, callback: callback("ERROR_ACCESS_DENIED", "", None)
    assert paths.shelf_usd_path() == str(paths._LOCAL_USD)
    read.side_effect = RuntimeError("Client unavailable")
    assert paths.shelf_usd_path() == str(paths._LOCAL_USD)
    read.side_effect = None
    monkeypatch.setattr(paths, "_TIMEOUT_S", 0)
    monkeypatch.setenv("INSPIRE_SWEEP_SHELF_USD_PATH", paths._REMOTE_USD)
    assert paths.shelf_usd_path() == str(paths._LOCAL_USD)
    read.return_value.stop.assert_called_once_with()


def test_explicit_shelf_and_root_precedence(paths, client, monkeypatch, tmp_path):
    suffix = "/Arena/Collected_speedrack_shape/speedrack_shape.usd"
    monkeypatch.setenv("SWEEP_POLICY_ASSET_ROOT", "omniverse://custom/shelf/")
    assert paths.shelf_usd_path() == "omniverse://custom/shelf" + suffix
    monkeypatch.setenv("INSPIRE_SWEEP_ASSET_ROOT", str(tmp_path))
    assert paths.shelf_usd_path() == str(tmp_path) + suffix
    monkeypatch.setenv("SWEEP_POLICY_SHELF_USD_PATH", "omniverse://custom/other.usd")
    assert paths.shelf_usd_path() == "omniverse://custom/other.usd"
    monkeypatch.setenv("INSPIRE_SWEEP_SHELF_USD_PATH", str(tmp_path / "shelf.usd"))
    assert paths.shelf_usd_path() == str(tmp_path / "shelf.usd")
    client.read_file_with_callback.assert_not_called()


@pytest.mark.parametrize("pointer", [False, True])
def test_missing_lfs_asset_reports_recovery(paths, tmp_path, monkeypatch, pointer):
    shelf = tmp_path / "speedrack_shape.usd"
    if pointer:
        shelf.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    monkeypatch.setattr(paths, "_LOCAL_USD", shelf)
    with pytest.raises(FileNotFoundError, match="git lfs pull"):
        paths.shelf_usd_path()
