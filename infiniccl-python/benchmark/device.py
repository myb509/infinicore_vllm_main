"""昇腾 / 摩尔（MUSA）双后端设备抽象，供 benchmark 与 pytest 共用。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class Backend(str, Enum):
    ASCEND = "ascend"
    MOORE = "moore"

    @classmethod
    def parse(cls, value: str | None) -> Backend:
        if value is None:
            return detect_backend()
        v = value.strip().lower()
        if v in ("ascend", "npu", "昇腾"):
            return cls.ASCEND
        if v in ("moore", "musa", "摩尔"):
            return cls.MOORE
        raise ValueError(f"unknown backend: {value!r}, use ascend|moore")


@dataclass(frozen=True)
class DeviceProfile:
    backend: Backend
    label: str
    chip_name: str
    infiniccl_device: str  # ASCEND | MOORE
    dev_prefix: str
    default_model: str
    e2e_skip_tp1: bool
    e2e_skip_tp1_note: str

    def data_dir(self, base: Path) -> Path:
        if self.backend == Backend.MOORE:
            return base / "moore"
        return base

    def results_json(self, base: Path) -> Path:
        return self.data_dir(base) / "results.json"

    def artifact_name(self, stem: str, cards_suffix: str = "") -> str:
        """如 kernel_results.json 或 kernel_results_2c.json"""
        if cards_suffix:
            return f"{stem}_{cards_suffix}.json"
        return f"{stem}.json"


def detect_backend() -> Backend:
    explicit = os.environ.get("INFINICCL_BENCH_BACKEND", "").strip().lower()
    if explicit in ("ascend", "npu"):
        return Backend.ASCEND
    if explicit in ("moore", "musa"):
        return Backend.MOORE
    import torch

    if hasattr(torch, "musa") and torch.musa.is_available():
        return Backend.MOORE
    if hasattr(torch, "npu") and torch.npu.is_available():
        return Backend.ASCEND
    raise RuntimeError(
        "未检测到可用后端，请设置 INFINICCL_BENCH_BACKEND=ascend|moore"
    )


def get_profile(backend: Backend | str | None = None) -> DeviceProfile:
    b = backend if isinstance(backend, Backend) else Backend.parse(
        backend if isinstance(backend, str) else None
    )
    if b == Backend.MOORE:
        return DeviceProfile(
            backend=Backend.MOORE,
            label="摩尔线程 MUSA",
            chip_name="S5000",
            infiniccl_device="MOORE",
            dev_prefix="musa",
            default_model="/root/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B",
            e2e_skip_tp1=True,
            e2e_skip_tp1_note=(
                "skipped: known vllm_musa tp=1 issue "
                "('NoneType' object has no attribute 'dtype' during engine init)"
            ),
        )
    return DeviceProfile(
        backend=Backend.ASCEND,
        label="昇腾 NPU",
        chip_name="910B",
        infiniccl_device="ASCEND",
        dev_prefix="npu",
        default_model="/root/autodl-tmp/Meta-Llama-3.1-8B-Instruct",
        e2e_skip_tp1=True,
        e2e_skip_tp1_note="skipped: known vllm_ascend tp=1 issue (tensor does not have a device)",
    )


def infiniccl_device_enum(profile: DeviceProfile):
    import infiniccl
    from infiniccl.infini_enum import DEVICE

    return getattr(DEVICE, profile.infiniccl_device)


def visible_device_count(profile: DeviceProfile | None = None) -> int:
    """当前进程可见的加速器数量（用于过滤矩阵中的非法卡数）。"""
    prof = profile or get_profile(detect_backend())
    torch = __import__("torch")
    if prof.backend == Backend.ASCEND:
        import torch_npu  # noqa: F401

        return max(0, int(torch.npu.device_count()))
    import torch_musa  # noqa: F401

    return max(0, int(torch.musa.device_count()))


def filter_card_list(cards_list: list[int], profile: DeviceProfile) -> tuple[list[int], list[int]]:
    """返回 (保留, 跳过) 两组卡数；跳过大于可见设备数的配置。"""
    max_cards = visible_device_count(profile)
    if max_cards <= 0:
        return cards_list, []
    kept = [c for c in cards_list if c <= max_cards]
    skipped = [c for c in cards_list if c > max_cards]
    return kept, skipped


def apply_visible_devices(env: dict[str, str], cards: int, profile: DeviceProfile) -> dict[str, str]:
    env = dict(env)
    devices = ",".join(str(i) for i in range(cards))
    if profile.backend == Backend.ASCEND:
        env["ASCEND_VISIBLE_DEVICES"] = devices
        env["ASCEND_RT_VISIBLE_DEVICES"] = devices
    else:
        env["MUSA_VISIBLE_DEVICES"] = devices
    env["INFINICCL_BENCH_BACKEND"] = profile.backend.value
    env["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"
    return env


def ray_runtime_env(cards: int, profile: DeviceProfile, project_root: Path) -> dict[str, str]:
    bench_dir = project_root / "benchmark"
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    parts = [str(project_root), str(bench_dir)]
    if existing_pythonpath:
        parts.append(existing_pythonpath)
    pythonpath = os.pathsep.join(parts)
    env = apply_visible_devices({}, cards, profile)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = pythonpath
    return env


def set_torch_device(rank: int, profile: DeviceProfile) -> str:
    """绑定逻辑卡并返回 torch device 字符串，如 npu:0 / musa:0。"""
    if profile.backend == Backend.ASCEND:
        import torch_npu  # noqa: F401

        torch = __import__("torch")
        torch.npu.set_device(rank)
    else:
        import torch_musa  # noqa: F401

        torch = __import__("torch")
        torch.musa.set_device(rank)
    return f"{profile.dev_prefix}:{rank}"


def sync_device(profile: DeviceProfile) -> None:
    torch = __import__("torch")
    backend = getattr(torch, profile.dev_prefix)
    backend.synchronize()


def add_backend_arg(parser) -> None:
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["ascend", "moore", "auto"],
        help="设备后端；默认 auto 按环境探测",
    )


def resolve_profile(backend_arg: str | None) -> DeviceProfile:
    if backend_arg in (None, "auto"):
        return get_profile(detect_backend())
    return get_profile(Backend.parse(backend_arg))


def bench_meta_note(profile: DeviceProfile, cards: int) -> str:
    return f"后端={profile.label} ({profile.chip_name}); 当前测试卡数={cards}"
