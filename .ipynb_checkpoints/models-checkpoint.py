"""
Thin adapters around the kev and laya repos so test.py can treat them the same way.

Expected layout (repos as siblings of this project):
    parent/
      this-project/   <- main.py, test.py, ...
      kev/
      laya/

Override locations with env vars KEV_REPO / LAYA_REPO.
"""
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
PARENT_DIR = PROJECT_DIR.parent

# Candidate reasons an echo was ordered. Edit to match your label schema.
ECHO_INDICATIONS = [
    "chest pain",
    "dyspnea / shortness of breath",
    "heart failure / LV function assessment",
    "murmur / valvular disease",
    "arrhythmia / atrial fibrillation",
    "syncope",
    "stroke / TIA / embolic source",
    "pre-operative evaluation",
    "follow-up of known condition",
    "other",
]


def _add_repo_to_path(env_var: str, default_name: str) -> Path:
    repo = Path(os.environ.get(env_var, PARENT_DIR / default_name)).resolve()
    if not repo.exists():
        raise FileNotFoundError(f"{default_name} repo not found at {repo} (set {env_var})")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


class BaseClassifier:
    name = "base"

    def __init__(self, labels: list[str] = ECHO_INDICATIONS):
        self.labels = labels

    def load(self):
        """Load weights / tokenizer / pipeline. Called once before predict."""
        raise NotImplementedError

    def predict(self, text: str) -> dict:
        """Return {'label': str, 'score': float | None, 'raw': any}."""
        raise NotImplementedError


class KevClassifier(BaseClassifier):
    name = "kev"

    def load(self):
        self.repo = _add_repo_to_path("KEV_REPO", "kev")
        # TODO: replace with kev's real entry point, e.g.
        # from kev import load_model
        # self.model = load_model(...)
        self.model = None

    def predict(self, text: str) -> dict:
        # TODO: call kev's inference API and map its output onto self.labels
        # out = self.model.classify(text, labels=self.labels)
        return {"label": None, "score": None, "raw": None}


class LayaClassifier(BaseClassifier):
    name = "laya"

    def load(self):
        self.repo = _add_repo_to_path("LAYA_REPO", "laya")
        # TODO: replace with laya's real entry point
        self.model = None

    def predict(self, text: str) -> dict:
        # TODO: call laya's inference API and map its output onto self.labels
        return {"label": None, "score": None, "raw": None}


REGISTRY = {
    "kev": KevClassifier,
    "laya": LayaClassifier,
}


def get_model(name: str) -> BaseClassifier:
    model = REGISTRY[name]()
    model.load()
    return model
