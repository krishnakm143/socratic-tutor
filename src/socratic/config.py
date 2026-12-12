"""Runtime configuration and asset loading."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .bkt import BKTParams
from .items import ItemBank
from .skills import SkillGraph


def default_data_dir() -> Path:
    env = os.getenv("SOCRATIC_DATA_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:  # repo checkout / editable install
        if (parent / "data" / "skill_graph.yaml").exists():
            return parent / "data"
    return Path.cwd() / "data"


@dataclass
class Settings:
    data_dir: Path = field(default_factory=default_data_dir)
    db_path: str = field(default_factory=lambda: os.getenv("SOCRATIC_DB", "var/socratic.db"))
    checkpoint_path: str = field(default_factory=lambda: os.getenv("SOCRATIC_CHECKPOINT_DB", "var/checkpoints.db"))
    default_policy: str = field(default_factory=lambda: os.getenv("SOCRATIC_POLICY", "adaptive"))
    max_questions: int = field(default_factory=lambda: int(os.getenv("SOCRATIC_MAX_QUESTIONS", "40")))
    # prerequisite-aware evidence propagation: off | up | down | both | full (see socratic.propagation)
    propagation: str = field(default_factory=lambda: os.getenv("SOCRATIC_PROPAGATION", "both"))
    use_llm_questions: bool = field(
        default_factory=lambda: os.getenv("SOCRATIC_LLM_QUESTIONS", "1").lower() in {"1", "true"}
    )

    @property
    def graph_path(self) -> Path:
        return self.data_dir / "skill_graph.yaml"

    @property
    def bank_path(self) -> Path:
        return self.data_dir / "item_bank.yaml"

    @property
    def params_path(self) -> Path:
        return self.data_dir / "bkt_params.json"


def load_graph(settings: Settings) -> SkillGraph:
    return SkillGraph.from_yaml(settings.graph_path)


def load_bank(settings: Settings) -> ItemBank:
    return ItemBank.from_yaml(settings.bank_path)


def load_params(settings: Settings, graph: SkillGraph) -> dict[str, BKTParams]:
    """Fitted per-skill BKT parameters, falling back to sensible defaults for missing skills."""
    fitted: dict[str, BKTParams] = {}
    if settings.params_path.exists():
        raw = json.loads(settings.params_path.read_text())
        fitted = {k: BKTParams.from_dict(v) for k, v in raw.get("skills", raw).items()}
    return {s: fitted.get(s, BKTParams()) for s in graph.ids}
