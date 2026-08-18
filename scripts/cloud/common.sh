#!/usr/bin/env bash
# Shared, fail-closed helpers for the cloud acceptance scripts.
set -Eeuo pipefail

utc_now() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

die() {
  printf '[cloud] ERROR: %s\n' "$*" >&2
  exit 1
}

require_command() {
  local command_name=${1:?command name is required}
  command -v "$command_name" >/dev/null 2>&1 || die "required command is missing: $command_name"
}

require_digest_ref() {
  local reference=${1:?image reference is required}
  [[ "$reference" =~ @sha256:[0-9a-f]{64}$ ]] || \
    die "image reference must end in @sha256:<64 hex characters>: $reference"
}

json_quote() {
  require_command python3
  python3 - "$@" <<'PY'
import json
import sys
print(json.dumps(sys.argv[1], ensure_ascii=False))
PY
}

json_argv() {
  require_command python3
  python3 - "$@" <<'PY'
import json
import re
import sys

arguments = sys.argv[1:]
masked = []
mask_next = False

def sensitive_name(value: str) -> bool:
    name = value.lstrip("-").split("=", 1)[0]
    return bool(re.fullmatch(
        r"(?:password|passwd|secret|token|key|api[_-]?key|credential)|"
        r"[a-z_]*(?:password|passwd|secret|token|key|credential)[a-z_]*",
        name,
        re.IGNORECASE,
    ))

for argument in arguments:
    if mask_next:
        masked.append("<redacted>")
        mask_next = False
        continue
    if "=" in argument:
        name, _value = argument.split("=", 1)
        if sensitive_name(name):
            masked.append(f"{name}=<redacted>")
            continue
    masked.append(argument)
    if sensitive_name(argument):
        mask_next = True
print(json.dumps(masked, ensure_ascii=False))
PY
}

run_and_record() {
  local event=${1:?event name is required}
  shift
  local started cwd rc argv_json
  started=$(utc_now)
  cwd=$PWD
  argv_json=$(json_argv "$@")
  set +e
  "$@"
  rc=$?
  set -e
  if [[ -n "${EVIDENCE_LOG:-}" ]]; then
    printf '{"utc":%s,"event":%s,"cwd":%s,"argv":%s,"exit":%d}\n' \
      "$(json_quote "$started")" "$(json_quote "$event")" "$(json_quote "$cwd")" \
      "$argv_json" "$rc" >>"$EVIDENCE_LOG"
  fi
  return "$rc"
}

sha256_file() {
  local path=${1:?file path is required}
  [[ -f "$path" ]] || die "file does not exist: $path"
  sha256sum "$path" | awk '{print $1}'
}

safe_cleanup_resource() {
  local name=${1:?resource name is required}
  local task_label=${2:?task label is required}
  local run_label=${3:?run label is required}
  [[ "$name" =~ ^open-duck-[a-z0-9][a-z0-9_.-]{0,80}$ ]] || die "unsafe resource name: $name"

  local labels
  labels=$(docker volume inspect "$name" --format '{{json .Labels}}' 2>/dev/null) || \
    die "refusing cleanup: resource not found: $name"
  [[ "$labels" == *"\"open-duck.task\":\"$task_label\""* ]] || \
    die "refusing cleanup: task label mismatch for $name"
  [[ "$labels" == *"\"open-duck.run_id\":\"$run_label\""* ]] || \
    die "refusing cleanup: run label mismatch for $name"
  docker volume rm "$name" >/dev/null
}
