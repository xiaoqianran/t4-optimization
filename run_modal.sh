#!/usr/bin/env bash
set -uo pipefail
RUN="$1"
BUDGET="${2:-0.25}"
WALL="${3:-160}"
ENTRY="${4:-modal_lab.py}"
SUITE="${5:-m07}"
ARGS=()
if [[ "$ENTRY" == "native_modal.py" ]]; then ARGS=(--suite "$SUITE"); fi
[[ "$ENTRY" == "modal_lab.py" || "$ENTRY" == "native_modal.py" ]] || exit 2
[[ "$WALL" =~ ^[0-9]+$ ]] || exit 2
[[ "$RUN" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
LOG="/tmp/t4-optimization-$RUN.log"
test ! -e "runs/$RUN" || exit 2
# One experiment per repo checkout; don't interrupt another user's tasks.
exec 9>/tmp/t4-optimization-run.lock
flock -n 9 || { echo "experiment already active" >&2; exit 3; }
active=$(modal container list --json) || exit 3
if ! python -c 'import json,sys; assert not any(c.get("app_name","").startswith("t4-optimization") for c in json.load(sys.stdin))' <<< "$active"; then
  echo "prior lab containers still active; refuse allocation" >&2
  exit 3
fi
cleanup() {
  mkdir -p "runs/$RUN"
  local id
  id=$(python - "$RUN" "$LOG" <<'PY'
import json,pathlib,re,sys
p=pathlib.Path("runs")/sys.argv[1]/"intent.json"
if p.exists():
    try:
        a=json.loads(p.read_text()).get("app_id")
        if a: print(a); raise SystemExit
    except (ValueError, OSError): pass
p=pathlib.Path(sys.argv[2])
if p.exists():
    m=re.search(r"modal\.com/apps/[^/\s]+/[^/\s]+/(ap-[a-zA-Z0-9]+)",p.read_text(errors="replace"))
    if m: print(m.group(1))
PY
)
  if [ -n "$id" ]; then
    echo "OWNED APP $id"
    modal app stop -y "$id" >"runs/$RUN/stop.txt" 2>&1 || true
    modal app info "$id" --json >"runs/$RUN/app-info.json" 2>"runs/$RUN/app-info-error.txt"
    modal container list --app-id "$id" --json >"runs/$RUN/containers.json"
  fi
  modal app list --json >"runs/$RUN/apps-after.json"
  modal container list --json >"runs/$RUN/all-containers-after.json"
  if [[ -n "$id" ]] && python - "$RUN" <<'PYVERIFY'
import json,pathlib,sys
p=pathlib.Path("runs")/sys.argv[1]
a=json.loads((p/"app-info.json").read_text())
c=json.loads((p/"containers.json").read_text())
assert a["lifecycle"]["state"]=="stopped" and c==[],(a["lifecycle"]["state"],c)
PYVERIFY
  then
    echo "RELEASE_VERIFIED app=$id"
  else
    echo "RELEASE_UNVERIFIED app=$id; no further GPU allocation" >&2
    return 3
  fi
}
trap 'rc=$?; cleanup || rc=3; python record_run.py "$RUN" --exit-code "$rc" || { [ "$rc" -ne 0 ] || rc=1; }; exit "$rc"' EXIT
timeout -s INT -k 10s "${WALL}s" modal run "$ENTRY" --run-id "$RUN" --budget "$BUDGET" "${ARGS[@]}" 2>&1 | tee "$LOG"
rc=$?
echo "RUN_RC=$rc"
exit "$rc"

