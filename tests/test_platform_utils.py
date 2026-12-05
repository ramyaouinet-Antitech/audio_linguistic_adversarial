import pytest

torch = pytest.importorskip("torch")
import platform_utils  # noqa: E402


def test_get_device_valid():
    assert platform_utils.get_device().split(":")[0] in ("cpu", "cuda", "mps")


def test_device_override(monkeypatch):
    monkeypatch.setenv("LING_ADV_DEVICE", "cpu")
    assert platform_utils.get_device() == "cpu"
    monkeypatch.setenv("LING_ADV_DEVICE", "tpu")
    with pytest.raises(ValueError):
        platform_utils.get_device()


def test_tensor_on_selected_device():
    dev = platform_utils.get_device()
    x = torch.ones(4, device=dev) * 2
    assert float(x.sum().cpu()) == 8.0
    platform_utils.free_memory()


def test_summary_keys():
    s = platform_utils.platform_summary()
    assert {"os", "machine", "torch", "device"} <= set(s)
