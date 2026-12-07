"""Device selection is deterministic and testable without physical GPUs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from course_project.rl import devices


def _torch(*, cuda: bool = False, count: int = 0, mps: bool = False, built: bool = True):
    return SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=Mock(return_value=cuda), device_count=Mock(return_value=count)
        ),
        backends=SimpleNamespace(
            mps=SimpleNamespace(
                is_available=Mock(return_value=mps), is_built=Mock(return_value=built)
            )
        ),
    )


@pytest.fixture
def install_torch(monkeypatch):
    def install(**kwargs):
        torch = _torch(**kwargs)
        monkeypatch.setattr(devices, "import_module", Mock(return_value=torch))
        return torch

    return install


def test_importing_devices_does_not_import_pytorch(monkeypatch) -> None:
    module_path = Path(devices.__file__)
    spec = importlib.util.spec_from_file_location("standalone_device_selection", module_path)
    assert spec is not None and spec.loader is not None
    torch_import = Mock(side_effect=AssertionError("unexpected import"))
    monkeypatch.setattr(importlib, "import_module", torch_import)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    torch_import.assert_not_called()


def test_auto_prefers_cuda_without_querying_metal(install_torch) -> None:
    torch = install_torch(cuda=True, count=2, mps=True)
    assert devices.resolve_device() == "cuda"
    torch.backends.mps.is_available.assert_not_called()


def test_auto_uses_metal_without_cuda(install_torch) -> None:
    torch = install_torch(mps=True)
    assert devices.resolve_device("auto") == "mps"
    torch.cuda.device_count.assert_not_called()


def test_auto_falls_back_to_cpu(install_torch) -> None:
    install_torch()
    assert devices.resolve_device() == "cpu"


def test_auto_does_not_select_cuda_with_no_visible_devices(install_torch) -> None:
    install_torch(cuda=True, count=0, mps=True)
    assert devices.resolve_device() == "mps"


def test_auto_handles_absent_metal_backend(install_torch) -> None:
    torch = install_torch()
    del torch.backends.mps
    assert devices.resolve_device() == "cpu"


def test_forced_cpu_needs_no_torch_or_accelerator_query(monkeypatch) -> None:
    torch_import = Mock(side_effect=AssertionError("unexpected import"))
    monkeypatch.setattr(devices, "import_module", torch_import)
    assert devices.resolve_device("cpu") == "cpu"
    torch_import.assert_not_called()


@pytest.mark.parametrize("requested", ["cuda", "cuda:0", "cuda:1"])
def test_explicit_cuda_is_honored(install_torch, requested) -> None:
    torch = install_torch(cuda=True, count=2, mps=True)
    assert devices.resolve_device(requested) == requested
    torch.cuda.device_count.assert_called_once_with()
    torch.backends.mps.is_available.assert_not_called()


def test_explicit_metal_is_honored_even_if_cuda_is_available(install_torch) -> None:
    torch = install_torch(cuda=True, count=1, mps=True)
    assert devices.resolve_device("mps") == "mps"
    torch.cuda.is_available.assert_not_called()


@pytest.mark.parametrize("requested", ["cuda", "cuda:0", "cuda:1"])
def test_unavailable_explicit_cuda_never_falls_back(install_torch, requested) -> None:
    torch = install_torch(mps=True)
    with pytest.raises(RuntimeError, match="CUDA was requested but is unavailable"):
        devices.resolve_device(requested)
    torch.backends.mps.is_available.assert_not_called()


@pytest.mark.parametrize(("requested", "count"), [("cuda:2", 2), ("cuda:3", 1), ("cuda", 0)])
def test_cuda_index_must_exist(install_torch, requested, count) -> None:
    install_torch(cuda=True, count=count, mps=True)
    with pytest.raises(RuntimeError, match=f"only {count} CUDA device"):
        devices.resolve_device(requested)


def test_unavailable_metal_does_not_fall_back_to_cuda(install_torch) -> None:
    torch = install_torch(cuda=True, count=1, built=True)
    with pytest.raises(RuntimeError, match="unavailable on this machine or process"):
        devices.resolve_device("mps")
    torch.cuda.is_available.assert_not_called()


@pytest.mark.parametrize("backend_missing", [False, True])
def test_missing_metal_build_reports_a_focused_error(install_torch, backend_missing) -> None:
    torch = install_torch(built=False)
    if backend_missing:
        del torch.backends.mps
    with pytest.raises(RuntimeError, match="PyTorch build has no MPS support"):
        devices.resolve_device("mps")


@pytest.mark.parametrize(
    "requested", ["", "gpu", "CUDA", "cuda:-1", "cuda:1.5", "cuda:01", "mps:0", None, 3]
)
def test_invalid_device_names_fail_before_import(requested, monkeypatch) -> None:
    torch_import = Mock(side_effect=AssertionError("unexpected import"))
    monkeypatch.setattr(devices, "import_module", torch_import)
    with pytest.raises(ValueError, match="device must be"):
        devices.resolve_device(requested)
    torch_import.assert_not_called()


def test_missing_pytorch_reports_optional_training_dependency(monkeypatch) -> None:
    monkeypatch.setattr(devices, "import_module", Mock(side_effect=ModuleNotFoundError("torch")))
    with pytest.raises(ImportError, match="use the 'train' extra"):
        devices.resolve_device()
