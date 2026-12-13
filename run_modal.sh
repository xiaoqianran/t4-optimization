#!/usr/bin/env bash
set -uo pipefail
RUN="$1"
BUDGET="${2:-0.25}"
WALL="${3:-160}"
[[ "$WALL" =~ ^[0-9]+$ ]] || exit 2
[[ "$RUN" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
LOG="/tmp/t4-optimization-$RUN.log"
test ! -e "runs/$RUN" || exit 2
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
  echo "CLEANUP_COMPLETE app=$id"
}
trap cleanup EXIT
timeout -s INT -k 10s "${WALL}s" modal run modal_lab.py --run-id "$RUN" --budget "$BUDGET" 2>&1 | tee "$LOG"
rc=$?
echo "RUN_RC=$rc"
exit "$rc"

