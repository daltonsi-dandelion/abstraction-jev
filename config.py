"""Load and validate the YAML run config."""
import argparse
import logging
from pathlib import Path

import yaml

VALID_MODES = {"test", "preview"}
VALID_MODELS = {"kev", "laya"}

# Sample values for testing. Anything set in config.yaml overrides these;
# anything left out of config.yaml falls back to them.
DEFAULTS = {
    "mode": "test",
    "data": {
        "s3_uri": "s3://my-research-bucket/echo/sample_narratives.parquet",  # placeholder
        "text_column": "narrative",
        "id_column": "echo_id",
        "aws_profile": None,  # None = SageMaker execution role / default credentials
    },
    "task": {
        "instructions": (
            "Based on this echocardiogram report, what was the primary reason "
            "the echocardiogram was ordered?"
        ),
        "labels": {
            "chest_pain": "Chest pain, angina, or suspected myocardial ischemia",
            "dyspnea": "Shortness of breath, dyspnea, or reduced exercise tolerance",
            "heart_failure": "Heart failure, cardiomyopathy, edema, or assessment of LV function / ejection fraction",
            "valvular": "Heart murmur or known or suspected valve disease",
            "arrhythmia": "Atrial fibrillation, palpitations, or another arrhythmia",
            "syncope": "Syncope, presyncope, or dizziness",
            "stroke_embolic": "Stroke, TIA, or search for a cardiac source of embolism",
            "endocarditis": "Fever, bacteremia, or suspected endocarditis",
            "pericardial": "Pericardial effusion, pericarditis, or tamponade",
            "hypertension": "Hypertension or hypertensive heart disease",
            "preoperative": "Pre-operative or pre-procedure evaluation",
            "follow_up": "Routine follow-up of a known cardiac condition",
            "other": "A reason that is stated but fits none of the other options",
            "not_stated": "The report does not say why the echocardiogram was ordered",
        },
    },
    "test": {
        "models": ["kev"],  # laya is still a stub
        "limit": 20,        # small sample for a quick test run; None = all rows
        "output": "results/test_predictions.csv",
        "n_runs": 1,        # >1 classifies every narrative this many times and reports agreement
        "baseline": None,   # path to an earlier predictions CSV to compare against
    },
    "kev": {
        "base_url": "http://127.0.0.1:8009",
        "model": "kev-latest",
        "api_key": None,
        "timeout_s": 60,
    },
    # Used by setup_kev.sh / weights_sync.sh, not by the Python suite
    "weights": {
        "s3_uri": None,       # e.g. s3://my-research-bucket/model-weights; None = no S3 storage
        "local_dir": "auto",  # auto = SageMaker folder that survives restarts, else ~/.cache/huggingface
    },
    # Used by make_annotation_task.py, not by the classification suite
    "annotation": {
        "predictions": "results/predictions.csv",
        "model": "kev",
        "model_family": "Kev",
        "model_size": None,          # e.g. "9B"; None = read from the predictions' model_version
        "evaluation_level": "Silver",
        "project_name": "Jev RFE Project",
        "documents_s3_uri": "s3://data-team-shared/jev-research-beta/echo-report-sample/echo_sample_11_11_2026.parquet",
        "document_id_column": "DH_DOCUMENT_ID",
        "document_text_column": "DOCUMENT_TEXT",
        "s3_bucket": "data-team-shared",
        "config_prefix": "abstraction/abstraction_labeling_configs/",
        "labelling_prefix": None,    # None = abstraction/dandelion/jev_rfe/<family>_<size>_<level>/ann/
        "shuffle_seed": None,
        "overwrite": False,
        "dry_run": False,
    },
    "logging": {"verbose": True},
}


def parse_config_arg(description: str, argv=None) -> Path:
    """The only CLI option: --config path/to/config.yaml."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", "-c", required=True, type=Path, help="Path to YAML config")
    return p.parse_args(argv).config


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open() as f:
        user = yaml.safe_load(f) or {}

    # Merge user values over defaults (one level of nesting is enough here)
    cfg = {}
    for key, default in DEFAULTS.items():
        val = user.get(key, default)
        cfg[key] = {**default, **(val or {})} if isinstance(default, dict) else val

    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    if cfg["mode"] not in VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {cfg['mode']!r}")
    if not cfg["data"]["s3_uri"]:
        raise ValueError("data.s3_uri is required")
    if not cfg["task"]["instructions"]:
        raise ValueError("task.instructions is required")
    labels = cfg["task"]["labels"]
    if not isinstance(labels, dict) or len(labels) < 2:
        raise ValueError("task.labels must map at least two label names to descriptions")
    bad = set(cfg["test"]["models"]) - VALID_MODELS
    if bad:
        raise ValueError(f"Unknown models {sorted(bad)}; choose from {sorted(VALID_MODELS)}")
    s3 = cfg["weights"]["s3_uri"]
    if s3 and not str(s3).startswith("s3://"):
        raise ValueError(f"weights.s3_uri must start with s3://, got {s3!r}")
    level = cfg["annotation"]["evaluation_level"]
    if level not in {"Bronze", "Silver", "Gold"}:
        raise ValueError(f"annotation.evaluation_level must be Bronze, Silver or Gold, got {level!r}")
    n_runs = cfg["test"]["n_runs"]
    if not isinstance(n_runs, int) or n_runs < 1:
        raise ValueError(f"test.n_runs must be a whole number of at least 1, got {n_runs!r}")
    baseline = cfg["test"]["baseline"]
    if baseline and not Path(baseline).is_file():
        raise ValueError(f"test.baseline file not found: {baseline}")

    cfg["config_path"] = str(path.resolve())
    return cfg


def setup_logging(cfg: dict) -> None:
    logging.basicConfig(
        level=logging.DEBUG if cfg["logging"]["verbose"] else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
