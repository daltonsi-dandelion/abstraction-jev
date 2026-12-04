"""
Build a manual-annotation task for the labelling widget from suite predictions.

    python make_annotation_task.py --config config.yaml

Settings are in the `annotation:` section of the config. For each kev checkpoint in
the predictions file (e.g. jaredpalmer/kev-9b@v1.0) it:

  1. takes that model's predicted reason for every document (first run if n_runs > 1),
  2. joins it to the document text on id = DH_DOCUMENT_ID,
  3. writes the widget's input CSV to s3://<bucket>/<labelling_prefix>/<task>_<UTC timestamp>_UTC.csv,
     e.g. kev_9b_silver_20261201_154328_UTC.csv (the widget's output: kev_9b_silver_completed_..._UTC.csv)
  4. writes the widget config to s3://<bucket>/<config_prefix>/<title>.json, where the title is
     "[Model Family] [Model Size] [Evaluation Level] - Jev RFE Project", e.g.
     "Kev 9B Silver - Jev RFE Project".

Evaluation levels:
  Bronze / Silver  reviewers see the predicted reason and mark it correct or incorrect,
                   and pick the correct reason when it is wrong.
  Gold             blind: reviewers see only the report and choose the reason themselves.

Prediction probabilities and confidence are never shown or written to the task.
Set annotation.dry_run: true to write everything under ./annotation_tasks/ instead of S3.
"""
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import load_config, parse_config_arg, setup_logging
from data import load_parquet

log = logging.getLogger("annotation")

REVIEW_LEVELS = {"Bronze", "Silver"}


def _size_from_version(version: str | None) -> str | None:
    """jaredpalmer/kev-9b@v1.0 -> 9B"""
    m = re.search(r"kev-([0-9.]+)[bB]", version or "")
    return f"{m.group(1)}B" if m else None


def _slug(*parts: str) -> str:
    return "_".join(p.lower().replace(".", "p").replace(" ", "_") for p in parts)


def _label_list(labels: dict) -> str:
    return "; ".join(f"{name} = {desc}" for name, desc in labels.items())


def build_task(a: dict, task: dict, preds: pd.DataFrame, docs: pd.DataFrame, size: str, ts: str):
    """Returns (input_df, widget_config, config_key, input_key)."""
    family, level = a["model_family"], a["evaluation_level"]
    id_col, text_col = a["document_id_column"], a["document_text_column"]
    labels = task["labels"]

    title = f"{family} {size} {level} - {a['project_name']}"
    slug = _slug(family, size, level)                     # e.g. kev_9b_silver
    prefix = (a["labelling_prefix"] or f"abstraction/dandelion/jev_rfe/{slug}/ann/").strip("/") + "/"
    input_file = f"{slug}_{ts}_UTC.csv"                   # e.g. kev_9b_silver_20261201_154328_UTC.csv
    output_file = f"{slug}_completed_{ts}_UTC.csv"

    merged = preds.merge(docs, left_on="id", right_on=id_col, how="inner")
    if level in REVIEW_LEVELS:
        rows = pd.DataFrame({
            id_col: merged[id_col],
            text_col: merged[text_col],
            "predicted_reason": merged["label"],
        })
        display = [id_col, "predicted_reason"]
        description = (
            "Read the echo report and check the model's answer. REASON: the primary reason this "
            "echocardiogram was ordered. Mark predicted_reason correct or incorrect. If it is "
            "incorrect, choose the correct reason in correct_reason (leave it blank when the "
            f"prediction is correct). Reasons: {_label_list(labels)}."
        )
        label_definitions = [
            {"name": "predicted_reason_correct", "widget_type": "dropdown",
             "options": ["correct", "incorrect"], "allow_other": False},
            {"name": "correct_reason", "widget_type": "dropdown",
             "options": list(labels), "allow_other": False},
        ]
    else:  # Gold: blind, no prediction shown
        rows = pd.DataFrame({id_col: merged[id_col], text_col: merged[text_col]})
        display = [id_col]
        description = (
            "Read the echo report and choose the primary reason this echocardiogram was ordered. "
            f"Reasons: {_label_list(labels)}."
        )
        label_definitions = [
            {"name": "reason", "widget_type": "dropdown", "options": list(labels), "allow_other": False},
        ]

    if a["shuffle_seed"] is not None:
        rows = rows.sample(frac=1, random_state=a["shuffle_seed"]).reset_index(drop=True)

    widget = {
        "title": title,
        "description": description,
        "order": None,
        "s3_bucket": a["s3_bucket"],
        "s3_labelling_prefix": prefix,
        "input_file": input_file,
        "output_file": output_file,
        "text_column": text_col,
        "additional_columns": list(rows.columns),
        "display_columns": display,
        "label_definitions": label_definitions,
        "autofill_rules": [],
        "underline_terms": [],
    }
    config_key = a["config_prefix"].strip("/") + f"/{title}.json"
    return rows, widget, config_key, prefix + input_file


def main(argv=None) -> int:
    cfg = load_config(parse_config_arg("Build a widget annotation task from predictions", argv))
    setup_logging(cfg)
    a, task = cfg["annotation"], cfg["task"]
    id_col, text_col = a["document_id_column"], a["document_text_column"]

    # --- predictions ------------------------------------------------------------
    preds = pd.read_csv(a["predictions"], dtype={"id": str})
    missing = {"id", "model", "label"} - set(preds.columns)
    if missing:
        log.error("Predictions file %s is missing columns: %s", a["predictions"], sorted(missing))
        return 1
    preds = preds[preds["model"] == a["model"]].copy()
    if "run" in preds.columns:
        preds = preds[preds["run"] == preds["run"].min()]
    if preds.empty:
        log.error("No rows for model '%s' in %s", a["model"], a["predictions"])
        return 1
    preds["id"] = preds["id"].str.strip()

    failed = preds["label"].isna()
    if failed.any():
        log.warning("%d of %d predictions have no label (errors, e.g. out of memory) and are left out "
                    "of the task. Rerun them first if the task should cover every document.",
                    failed.sum(), len(preds))
        preds = preds[~failed]

    # --- one task per checkpoint --------------------------------------------------
    if a["model_size"]:
        groups = {a["model_size"]: preds}
    elif "model_version" in preds.columns and preds["model_version"].notna().any():
        groups = {}
        for version, g in preds.groupby("model_version"):
            size = _size_from_version(version)
            if not size:
                log.error("Can't read a size from model_version %r; set annotation.model_size", version)
                return 1
            groups[size] = g
    else:
        log.error("The predictions don't record which kev checkpoint made them (no model_version "
                  "column; files from before this change). Set annotation.model_size, e.g. 9B.")
        return 1

    # --- documents ------------------------------------------------------------------
    docs = load_parquet(a["documents_s3_uri"], aws_profile=cfg["data"]["aws_profile"], columns=[id_col, text_col])
    docs[id_col] = docs[id_col].astype(str).str.strip()
    dupes = docs[id_col].duplicated()
    if dupes.any():
        log.warning("%d duplicate %s values in the documents; keeping the first of each", dupes.sum(), id_col)
        docs = docs[~dupes]

    # --- build and write ----------------------------------------------------------------
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")   # always UTC, whatever the machine's clock
    fs = None
    if not a["dry_run"]:
        import s3fs
        profile = cfg["data"]["aws_profile"]
        fs = s3fs.S3FileSystem(profile=profile) if profile else s3fs.S3FileSystem()

    for size, g in groups.items():
        if g["id"].duplicated().any():
            log.error("Kev %s: some documents have more than one prediction (e.g. several checkpoints or "
                      "runs in one file without model_version / run columns). Use a predictions file "
                      "from a single checkpoint and run.", size)
            return 1
        rows, widget, config_key, input_key = build_task(a, task, g, docs, size, ts)
        unmatched = len(g) - len(rows)
        if rows.empty:
            log.error("%s: none of the %d predicted ids match %s in the documents. Check that the "
                      "ids are the same kind (e.g. both DH_DOCUMENT_ID).", widget["title"], len(g), id_col)
            return 1
        if unmatched:
            log.warning("%s: %d predicted ids have no matching document and are left out", widget["title"], unmatched)

        if a["dry_run"]:
            root = Path("annotation_tasks") / a["s3_bucket"]
            (root / input_key).parent.mkdir(parents=True, exist_ok=True)
            (root / config_key).parent.mkdir(parents=True, exist_ok=True)
            rows.to_csv(root / input_key, index=False)
            (root / config_key).write_text(json.dumps(widget, indent=2))
            rows_where = f"{root / input_key}  (dry run: not uploaded)"
            where = f"{root / config_key}  (dry run: not uploaded)"
        else:
            config_uri = f"{a['s3_bucket']}/{config_key}"
            if fs.exists(config_uri) and not a["overwrite"]:
                log.error("A config named '%s' already exists at s3://%s. Set annotation.overwrite: true "
                          "to replace it (an annotation already in progress would point at the new rows).",
                          widget["title"], config_uri)
                return 1
            with fs.open(f"{a['s3_bucket']}/{input_key}", "w") as f:
                rows.to_csv(f, index=False)
            with fs.open(config_uri, "w") as f:
                f.write(json.dumps(widget, indent=2))
            rows_where = f"s3://{a['s3_bucket']}/{input_key}"
            where = f"s3://{config_uri}"

        print(f"\n{widget['title']}")
        print(f"  documents:   {len(rows)}")
        print(f"  input rows:  {rows_where}")
        print(f"  config:      {where}")
    if a["dry_run"]:
        print("\nDry run: nothing was written to S3. The CSV contains report text; "
              "delete annotation_tasks/ after reviewing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
