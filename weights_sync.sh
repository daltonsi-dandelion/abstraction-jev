#!/usr/bin/env bash
# Store open model weights in S3 and restore them to the local (SageMaker) cache.
#
#   ./weights_sync.sh status   # where weights live, what is local, what is in S3
#   ./weights_sync.sh pull     # S3 -> local cache, every stored model (skips ones already present)
#   ./weights_sync.sh pull models--jaredpalmer--kev-9b models--Qwen--Qwen3.5-9B-Base   # only these
#   ./weights_sync.sh push     # local cache -> S3 (skips models already stored unchanged)
#
# setup_kev.sh runs `pull` before starting kev and `push` once kev is up, so the
# first run downloads from Hugging Face and stores the weights in S3, and every
# later run (new instance, restarted space, no internet) restores them from S3.
# This covers every model in the Hugging Face cache: kev, its Qwen base model,
# and later Laya or an open-source LLM if they download through Hugging Face too.
#
# Settings come from the `weights:` section of config.yaml (CONFIG=other.yaml to
# use another file). Environment variables override them:
#   WEIGHTS_S3_URI  s3://bucket/prefix where weights are stored (empty = no S3)
#   HF_HOME         local weights cache. Default ("auto"):
#                     SageMaker notebook instance -> ~/SageMaker/hf-cache (the only folder kept on stop)
#                     SageMaker Studio space      -> ~/.cache/huggingface (home is kept on restart)
#                     anywhere else               -> ~/.cache/huggingface
#   WEIGHTS_FORCE=1 pull: overwrite models already present; push: re-upload all
#
# Storage format: one tar per model folder (s3://.../models--Qwen--Qwen3.5-4B-Base.tar).
# The Hugging Face cache links each version's files to shared blobs; a plain
# `aws s3 sync` would follow those links, store every file twice and restore a
# broken cache. A tar per model keeps the cache exactly as Hugging Face wrote it.
# Newer Hugging Face versions keep large files in a shared store (hub/blobs/xx/...)
# and only link to them from the model folder; each model's tar includes the
# shared files it links to, and restoring puts them back in the shared store.
#
# Needs the AWS CLI and an IAM role (SageMaker execution role) with
# s3:ListBucket, s3:GetObject and s3:PutObject on the bucket/prefix.

_WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SM_METADATA_FILE="${SM_METADATA_FILE:-/opt/ml/metadata/resource-metadata.json}"

_wlog()  { printf '\033[1m[weights]\033[0m %s\n' "$*"; }
_wwarn() { printf '\033[33m[weights] WARNING:\033[0m %s\n' "$*" >&2; }

# Read section.key from the YAML config; prints nothing if unavailable
_cfg_get() {
  local cfg="${CONFIG:-$_WS_DIR/config.yaml}"
  [[ -f "$cfg" ]] || return 0
  python3 - "$cfg" "$1" "$2" <<'PY' 2>/dev/null || true
import sys, yaml
cfg, section, key = sys.argv[1:4]
val = ((yaml.safe_load(open(cfg)) or {}).get(section) or {}).get(key)
if val not in (None, ""):
    print(val)
PY
}

# Sets WEIGHTS_S3_URI, HF_HOME (exported) and WEIGHTS_WHERE
weights_resolve() {
  WEIGHTS_S3_URI="${WEIGHTS_S3_URI:-$(_cfg_get weights s3_uri)}"
  WEIGHTS_S3_URI="${WEIGHTS_S3_URI%/}"
  if [[ -n "$WEIGHTS_S3_URI" && "$WEIGHTS_S3_URI" != s3://* ]]; then
    _wwarn "weights.s3_uri must start with s3:// (got '$WEIGHTS_S3_URI'); S3 sync is off"
    WEIGHTS_S3_URI=""
  fi

  if [[ -f "$SM_METADATA_FILE" && -d "$HOME/SageMaker" ]]; then
    WEIGHTS_WHERE="SageMaker notebook instance"; local auto="$HOME/SageMaker/hf-cache"
  elif [[ -f "$SM_METADATA_FILE" ]]; then
    WEIGHTS_WHERE="SageMaker Studio"; local auto="$HOME/.cache/huggingface"
  else
    WEIGHTS_WHERE="not SageMaker"; local auto="$HOME/.cache/huggingface"
  fi

  if [[ -z "${HF_HOME:-}" ]]; then
    local cfg_dir; cfg_dir="$(_cfg_get weights local_dir)"
    if [[ -n "$cfg_dir" && "$cfg_dir" != "auto" ]]; then
      HF_HOME="${cfg_dir/#\~/$HOME}"
    else
      HF_HOME="$auto"
    fi
  fi
  export HF_HOME WEIGHTS_S3_URI
  mkdir -p "$HF_HOME/hub"
}

_need_aws() {
  if ! command -v aws >/dev/null 2>&1; then
    _wwarn "AWS CLI not found; skipping S3 sync (pip install awscli, or use a SageMaker image)"
    return 1
  fi
}

_split_uri() {  # sets _BUCKET and _PREFIX from WEIGHTS_S3_URI
  local rest="${WEIGHTS_S3_URI#s3://}"
  _BUCKET="${rest%%/*}"
  _PREFIX="${rest#"$_BUCKET"}"; _PREFIX="${_PREFIX#/}"
}

_remote_models() {  # "<bytes> <name.tar>" for each stored model
  { aws s3 ls "$WEIGHTS_S3_URI/" 2>/dev/null || true; } | awk '$4 ~ /^models--.*\.tar$/ {print $3, $4}'
}

# Newer Hugging Face downloads keep large files in a shared store
# (hub/blobs/<xx>/<sha256>) and only link to them from models--*/blobs.
# Prints the shared files a model links to, as paths relative to hub/.
# Returns 1 if any link points to a missing file (download incomplete).
_model_shared_files() {
  local dir hub link target missing=0
  dir="$(cd "$1" && pwd -P)"; hub="$(dirname "$dir")"
  while IFS= read -r link; do
    target="$(readlink -f -- "$link" 2>/dev/null || true)"
    if [[ -z "$target" || ! -f "$target" ]]; then missing=1; continue; fi
    case "$target" in
      "$dir"/*) ;;                                    # inside the model folder
      "$hub"/*) printf '%s\n' "${target#"$hub"/}" ;;  # shared store
      *) missing=1 ;;                                 # outside the cache: can't store
    esac
  done < <(find "$dir" -type l)
  return "$missing"
}

# Bytes of a model: its folder plus the shared files it links to ($2: list from above)
_model_bytes() {
  local hub total f
  hub="$(cd "$1/.." && pwd -P)"; total=$(du -sb "$1" | cut -f1)
  while IFS= read -r f; do
    [[ -n "$f" ]] && total=$(( total + $(stat -c %s "$hub/$f") ))
  done <<< "$2"
  echo "$total"
}

# weights_pull [model-folder-name ...]
# With names (e.g. models--jaredpalmer--kev-9b), restores only those; without, restores everything stored.
weights_pull() {
  [[ -n "$WEIGHTS_S3_URI" ]] || { _wlog "No weights.s3_uri set; not restoring from S3"; return 0; }
  _need_aws || return 0
  local hub="$HF_HOME/hub" bytes tarname name restored=0 want
  rm -rf "$hub"/.restore-*   # leftovers from an interrupted restore
  local listing; listing="$(_remote_models)"
  if (( $# > 0 )); then
    local filtered=""
    for want in "$@"; do
      if grep -q " $want\.tar\$" <<< "$listing"; then
        filtered+="$(grep " $want\.tar\$" <<< "$listing")"$'\n'
      else
        _wlog "$want is not in S3 yet; kev will download it and it will be stored after kev starts"
      fi
    done
    listing="$(sed '/^$/d' <<< "$filtered")"
  fi
  if [[ -z "$listing" ]]; then
    (( $# > 0 )) || _wlog "Nothing stored at $WEIGHTS_S3_URI yet; weights will download from Hugging Face and be stored after kev starts"
    return 0
  fi
  while read -r bytes tarname; do
    name="${tarname%.tar}"
    if [[ -d "$hub/$name" && -z "${WEIGHTS_FORCE:-}" ]]; then
      if _model_shared_files "$hub/$name" >/dev/null; then
        _wlog "Already local: $name"; continue
      fi
      _wlog "Local copy of $name is missing files; restoring it"
    fi
    local free_b; free_b=$(( $(df -Pk "$hub" | awk 'NR==2 {print $4}') * 1024 ))
    if (( free_b < bytes )); then
      _wwarn "Not enough disk for $name ($((bytes/1024/1024/1024)) GB needed, $((free_b/1024/1024/1024)) GB free); skipping"
      continue
    fi
    _wlog "Restoring $name ($((bytes/1024/1024)) MB) from S3"
    local tmp="$hub/.restore-$name.$$"
    rm -rf "$tmp"; mkdir -p "$tmp"
    if aws s3 cp "$WEIGHTS_S3_URI/$tarname" - --only-show-errors | tar -C "$tmp" -xf -; then
      # Shared-store files go back to hub/blobs (content-addressed: keep any already there)
      if [[ -d "$tmp/blobs" ]]; then
        local f rel
        while IFS= read -r f; do
          rel="${f#"$tmp"/}"
          if [[ ! -e "$hub/$rel" ]]; then mkdir -p "$(dirname "$hub/$rel")"; mv "$f" "$hub/$rel"; fi
        done < <(find "$tmp/blobs" -type f)
      fi
      rm -rf "$hub/$name"; mv "$tmp/$name" "$hub/$name"; rm -rf "$tmp"
      restored=$((restored + 1))
    else
      rm -rf "$tmp"; _wwarn "Failed to restore $name; it will download from Hugging Face instead"
    fi
  done <<< "$listing"
  _wlog "Restored $restored model(s) into $hub"
}

weights_push() {
  [[ -n "$WEIGHTS_S3_URI" ]] || { _wlog "No weights.s3_uri set; not storing weights in S3"; return 0; }
  _need_aws || return 0
  _split_uri
  local hub="$HF_HOME/hub" dir name bytes key remote shared list stored=0 skipped=0
  shopt -s nullglob
  for dir in "$hub"/models--*/; do
    dir="${dir%/}"; name="$(basename "$dir")"
    if [[ -n "$(find "$dir" -name '*.incomplete' -print -quit)" ]]; then
      _wwarn "$name is still downloading; not storing it yet"; continue
    fi
    if ! shared="$(_model_shared_files "$dir")"; then
      _wwarn "$name links to files that are missing (incomplete download?); not storing it"; continue
    fi
    shared="$(sort -u <<< "$shared" | sed '/^$/d')"
    bytes=$(_model_bytes "$dir" "$shared")
    key="${_PREFIX:+$_PREFIX/}$name.tar"
    remote=$(aws s3api head-object --bucket "$_BUCKET" --key "$key" \
               --query 'Metadata."local-bytes"' --output text 2>/dev/null || true)
    if [[ "$remote" == "$bytes" && -z "${WEIGHTS_FORCE:-}" ]]; then
      skipped=$((skipped + 1)); continue
    fi
    _wlog "Storing $name ($((bytes/1024/1024)) MB) in $WEIGHTS_S3_URI"
    list="$(mktemp)"; [[ -n "$shared" ]] && printf '%s\n' "$shared" > "$list"
    # The archive holds the model folder plus the shared-store files it links to
    if tar -C "$hub" -cf - --exclude='*.lock' --exclude='*.incomplete' "$name" -T "$list" \
         | aws s3 cp - "s3://$_BUCKET/$key" --only-show-errors \
             --expected-size $((bytes + bytes / 20 + 1048576)) --metadata "local-bytes=$bytes"; then
      stored=$((stored + 1))
    else
      _wwarn "Failed to store $name in S3"
    fi
    rm -f "$list"
  done
  shopt -u nullglob
  _wlog "Stored $stored model(s) in S3; $skipped already up to date"
}

weights_status() {
  local free_gb; free_gb=$(df -Pk "$HF_HOME" | awk 'NR==2 {printf "%d", $4/1024/1024}')
  _wlog "Environment:  $WEIGHTS_WHERE"
  _wlog "Local cache:  $HF_HOME (${free_gb} GB free)"
  shopt -s nullglob
  local d any=0 shared note
  for d in "$HF_HOME"/hub/models--*/; do
    d="${d%/}"; any=1; note=""
    shared="$(_model_shared_files "$d")" || note="  (incomplete: missing files)"
    shared="$(sort -u <<< "$shared" | sed '/^$/d')"
    printf '    %-8s %s%s\n' "$(numfmt --to=iec "$(_model_bytes "$d" "$shared")")" "$(basename "$d")" "$note"
  done
  shopt -u nullglob
  (( any )) || echo "    (no models)"
  if [[ -z "$WEIGHTS_S3_URI" ]]; then
    _wlog "S3:           not set (weights.s3_uri in config.yaml)"
  elif _need_aws; then
    _wlog "S3:           $WEIGHTS_S3_URI"
    local listing; listing="$(_remote_models)"
    if [[ -z "$listing" ]]; then echo "    (nothing stored yet)"
    else awk '{printf "    %-8s %s\n", sprintf("%.1fG", $1/1024/1024/1024), $2}' <<< "$listing"; fi
  fi
}

# Run as a command (not when sourced by setup_kev.sh)
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  set -euo pipefail
  weights_resolve
  case "${1:-status}" in
    pull)   shift; weights_pull "$@" ;;   # optional: model folder names to restore
    push)   weights_push ;;
    status) weights_status ;;
    *) echo "Usage: $0 {status|pull|push}" >&2; exit 2 ;;
  esac
fi
