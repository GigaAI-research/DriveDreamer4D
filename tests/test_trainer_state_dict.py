import importlib
import importlib.util
from pathlib import Path
import sys
import types

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubModuleBase:
    """Minimal nn.Module substitute enforcing PyTorch strict load_state_dict rules."""

    def __init__(self):
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})

    def __setattr__(self, name, value):
        if isinstance(value, _StubModuleBase) and hasattr(self, "_modules"):
            self._modules[name] = value
        else:
            object.__setattr__(self, name, value)

    def register_buffer(self, name, value):
        if "." in name:
            raise KeyError("buffer name cannot contain dots")
        self._buffers[name] = value

    def state_dict(self, prefix=""):
        out = {f"{prefix}{k}": v for k, v in self._buffers.items()}
        for mod_name, child in self._modules.items():
            out.update(child.state_dict(prefix=f"{prefix}{mod_name}."))
        return out

    def load_state_dict(self, state_dict, strict=True):
        expected_map = {}

        def _collect(module, prefix=""):
            for buf_name in module._buffers:
                expected_map[f"{prefix}{buf_name}"] = (module, buf_name)
            for mod_name, child in module._modules.items():
                _collect(child, f"{prefix}{mod_name}.")

        _collect(self)
        expected = set(expected_map.keys())
        provided = set(state_dict.keys())
        missing = sorted(expected - provided)
        unexpected = sorted(provided - expected)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Error(s) in loading state_dict for {type(self).__name__}: "
                f"missing={missing}, unexpected={unexpected}"
            )
        for key in expected & provided:
            mod, buf_name = expected_map[key]
            mod._buffers[buf_name] = state_dict[key]
        return (missing, unexpected)


def _load_base_trainer_module(monkeypatch):
    """Load models.trainers.base directly, stubbing missing runtime ML packages."""
    try:
        return importlib.import_module("models.trainers.base")
    except Exception:
        pass

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = object
    torch_mod.no_grad = lambda: (lambda fn: fn)
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = _StubModuleBase
    torch_mod.nn = nn_mod

    omegaconf_mod = types.ModuleType("omegaconf")
    omegaconf_mod.OmegaConf = object

    basics_mod = types.ModuleType("models.gaussians.basics")
    basics_mod.dataclass_camera = object
    basics_mod.dataclass_gs = object
    basics_mod.rasterization = lambda *args, **kwargs: None

    stubs = {
        "omegaconf": omegaconf_mod,
        "numpy": types.ModuleType("numpy"),
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "kornia": types.ModuleType("kornia"),
        "viser": types.ModuleType("viser"),
        "nerfview": types.ModuleType("nerfview"),
        "pytorch_msssim": types.ModuleType("pytorch_msssim"),
        "torchmetrics": types.ModuleType("torchmetrics"),
        "torchmetrics.image": types.ModuleType("torchmetrics.image"),
        "torchmetrics.image.lpip": types.ModuleType("torchmetrics.image.lpip"),
        "models.gaussians": types.ModuleType("models.gaussians"),
        "models.gaussians.basics": basics_mod,
    }
    stubs["pytorch_msssim"].SSIM = object
    stubs["nerfview"].CameraState = object
    stubs["torchmetrics.image"].PeakSignalNoiseRatio = object
    stubs["torchmetrics.image.lpip"].LearnedPerceptualImagePatchSimilarity = object

    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location(
        "test_models_trainers_base",
        REPO_ROOT / "models" / "trainers" / "base.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _as_buffer_value(base_mod, value: float):
    tensor_fn = getattr(base_mod.torch, "tensor", None)
    if callable(tensor_fn):
        return tensor_fn([value])
    return value


def _make_trainer_and_submodel(base_mod):
    trainer = base_mod.BasicTrainer.__new__(base_mod.BasicTrainer)
    base_mod.nn.Module.__init__(trainer)
    lpips_mod = base_mod.nn.Module()
    lpips_mod.register_buffer("legacy_buf", _as_buffer_value(base_mod, 1.0))
    trainer.lpips = lpips_mod

    submodel = base_mod.nn.Module()
    submodel.register_buffer("means", _as_buffer_value(base_mod, 0.0))

    trainer.models = {"Background": submodel}
    trainer.gaussian_classes = {"Background": base_mod.GSModelType.Background}
    return trainer, submodel


def test_load_state_dict_ignores_metric_version_mismatch(monkeypatch):
    """Verify mismatched torchmetrics keys in trainer state_dict do not raise."""
    base_mod = _load_base_trainer_module(monkeypatch)
    trainer, submodel = _make_trainer_and_submodel(base_mod)

    checkpoint_state_dict = {
        "step": 30000,
        "lpips.net.lin0.model.1.weight": _as_buffer_value(base_mod, 42.0),
        "models": {
            "Background": {"means": _as_buffer_value(base_mod, 99.0)},
        },
    }

    trainer.load_state_dict(checkpoint_state_dict, load_only_model=True, strict=True)
    assert trainer.step == 30000
    assert submodel.step == 30000
    loaded_means = submodel.state_dict()["means"]
    if hasattr(loaded_means, "item"):
        assert loaded_means.item() == 99.0
    else:
        assert loaded_means == 99.0


def test_load_state_dict_preserves_strict_for_submodels(monkeypatch):
    """Verify strict=True still raises when a scene model state_dict mismatches."""
    base_mod = _load_base_trainer_module(monkeypatch)
    trainer, _ = _make_trainer_and_submodel(base_mod)

    checkpoint_state_dict = {
        "step": 30000,
        "models": {
            "Background": {"wrong_key": _as_buffer_value(base_mod, 1.0)},
        },
    }

    with pytest.raises(RuntimeError):
        trainer.load_state_dict(
            checkpoint_state_dict, load_only_model=True, strict=True
        )
