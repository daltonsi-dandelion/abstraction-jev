#!/usr/bin/env bash
# Download a model from Hugging Face on a cheap instance and store it in S3,
# so an expensive GPU instance can restore it instead of downloading it.
#
# Usage (from the project folder):
#   ./stage_weights.sh                                   # kev-27B, v1.0
#   ./stage_weights.sh jaredpalmer/kev-27b v1.0
#   CLEANUP=1 ./stage_weights.sh                         # delete the local copy once it is safely in S3
#
# Only for models that are a single Hugging Face repo, like kev-27B (full weights).
# kev-0.8B / 4B / 9B are adapters on a Qwen base model whose exact version kev
# chooses; let setup_kev.sh download those on the GPU instance instead.
#
# Needs: weights.s3_uri in config.yaml (or WEIGHTS_S3_URI), the AWS CLI, and
# enough disk for the model (kev-27B: ~51 GB; the script checks before downloading).
# Safe to rerun: an interrupted download resumes, and a model already stored
# unchanged in S3 is not uploaded again.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CONFIG="${CONFIG:-$SCRIPT_DIR/config.yaml}"
# shellcheck source=weights_sync.sh
source "$SCRIPT_DIR/weights_sync.sh"

REPO="${1:-jaredpalmer/kev-27b}"
REVISION="${2:-v1.0}"
MODEL_DIR_NAME="models--${REPO//\//--}"

log()  { printf '\n\033[1m[stage]\033[0m %s\n' "$*"; }
die()  { printf '\n\033[31m[stage] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# --- 1. Where the weights go -----------------------------------------------------
weights_resolve
[[ -n "$WEIGHTS_S3_URI" ]] || die "Set weights.s3_uri in $(basename "$CONFIG") (or WEIGHTS_S3_URI) first."
command -v aws >/dev/null 2>&1 || die "The AWS CLI is required (it is preinstalled on SageMaker images)."
log "Model:        $REPO @ $REVISION"
log "Local cache:  $HF_HOME ($WEIGHTS_WHERE)"
log "S3:           $WEIGHTS_S3_URI"

# --- 2. Already stored? -------------------------------------------------------------
if _remote_models | awk '{print $2}' | grep -qx "$MODEL_DIR_NAME.tar" && [[ -z "${WEIGHTS_FORCE:-}" ]]; then
  log "$REPO is already stored in S3. Nothing to do (WEIGHTS_FORCE=1 to redo it)."
  exit 0
fi

# --- 3. huggingface_hub (small; no need for kev's full environment) -----------------
if ! python3 -c "import huggingface_hub" 2>/dev/null; then
  log "Installing huggingface_hub"
  python3 -m pip install --quiet --user huggingface_hub || python3 -m pip install --quiet huggingface_hub
fi

# --- 4. Size check, then download (resumes if interrupted) -------------------------
log "Checking the model's size and your free disk"
python3 - "$REPO" "$REVISION" "$HF_HOME" <<'PY'
import shutil, sys
from huggingface_hub import HfApi, snapshot_download

repo, revision, hf_home = sys.argv[1:4]
info = HfApi().model_info(repo, revision=revision, files_metadata=True)
total = sum((f.size or 0) for f in info.siblings)
free = shutil.disk_usage(hf_home).free
gb = lambda b: b / 1024**3
print(f"  {repo} @ {revision}: {gb(total):.1f} GB in {len(info.siblings)} files (commit {info.sha[:8]})")
print(f"  free disk: {gb(free):.1f} GB")
if free < total * 1.05:
    sys.exit(f"  Not enough disk: need about {gb(total * 1.05):.0f} GB. Increase the space's storage "
             "or set weights.local_dir to a bigger volume.")

print("  downloading (rerun the script to resume if it stops)...", flush=True)
path = snapshot_download(repo, revision=revision)
print(f"  done: {path}")
PY

# --- 5. Verify the download is complete -----------------------------------------------
LOCAL="$HF_HOME/hub/$MODEL_DIR_NAME"
[[ -d "$LOCAL" ]] || die "Expected $LOCAL after the download, but it is missing."
if [[ -n "$(find "$LOCAL" -name '*.incomplete' -print -quit)" ]]; then
  die "Some files are incomplete. Rerun this script to resume the download."
fi
[[ -f "$LOCAL/refs/$REVISION" ]] || die "The $REVISION tag was not recorded in the cache; kev would not find it by tag."
shared="$(_model_shared_files "$LOCAL")" || die "Some files the model links to are missing. Rerun this script to resume the download."
log "Download complete: $(numfmt --to=iec "$(_model_bytes "$LOCAL" "$(sort -u <<< "$shared" | sed '/^$/d')")") for $REPO"

# --- 6. Store in S3 and confirm -----------------------------------------------------
log "Storing in S3 (this streams the files; no extra local disk needed)"
weights_push
stored=$(_remote_models | awk -v n="$MODEL_DIR_NAME.tar" '$2 == n {print $1}')
[[ -n "$stored" ]] || die "Upload finished but $MODEL_DIR_NAME.tar is not listed in $WEIGHTS_S3_URI."
log "Stored: $WEIGHTS_S3_URI/$MODEL_DIR_NAME.tar ($((stored / 1024 / 1024 / 1024)) GB)"

# --- 7. Optional: free the local disk ---------------------------------------------------
if [[ "${CLEANUP:-}" == "1" ]]; then
  log "Removing the local copy (it is safely in S3)"
  rm -rf "$LOCAL"
fi

log "Next, on the GPU instance (80 GB-class GPU for kev-27B), from the project folder:"
printf '    KEV_MODEL=%s@%s ./setup_kev.sh\n' "$REPO" "$REVISION"
printf '  It restores the weights from S3 before starting kev. Add HF_HUB_OFFLINE=1 if that instance has no internet.\n\n'
