from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from device import DeviceProfile, resolve_profile


@dataclass(frozen=True)
class BenchConfig:
    repo_root: Path
    project_root: Path
    output_dir: Path
    profile: DeviceProfile
    python_bin: str = "python3"
    card_candidates: tuple[int, ...] = (1, 2, 4, 8)
    default_cards: int = 4
    default_prompt_count: int = 32
    default_max_tokens: int = 128

    @property
    def default_model(self) -> str:
        return self.profile.default_model


def build_config(backend: str | None = None) -> BenchConfig:
    project_root = Path(__file__).resolve().parents[1]
    repo_root = project_root.parent
    profile = resolve_profile(backend)
    base_data = project_root / "dashboard" / "data"
    output_dir = profile.data_dir(base_data)
    output_dir.mkdir(parents=True, exist_ok=True)
    return BenchConfig(
        repo_root=repo_root,
        project_root=project_root,
        output_dir=output_dir,
        profile=profile,
    )
