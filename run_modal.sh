#!/usr/bin/env bash
set -uo pipefail
RUN="$1"
BUDGET="${2:-0}"
WALL="${3:-4200}"
ENTRY="${4:-modal_lab.py}"
SUITE="${5:-m07}"
ARGS=()
IS_M12=0
if [[ "$ENTRY" == "native_modal.py" ]]; then ARGS=(--suite "$SUITE"); fi
if [[ "$ENTRY" == "m12_profile_modal.py" ]]; then
  IS_M12=1
  export T4_M12_VOLUME_NAME="t4-m12-run"
fi
if [[ "$ENTRY" == "m12_ncu_modal.py" ]]; then
  IS_M12=1
  export T4_M12_VOLUME_NAME="t4-m12-01-run"
fi
if [[ "$ENTRY" == "m16_engine_modal.py" ]]; then
  IS_M12=1
  export T4_M12_VOLUME_NAME="t4-m16-run"
fi
[[ "$ENTRY" == "modal_lab.py" || "$ENTRY" == "native_modal.py" || "$ENTRY" == "m12_profile_modal.py" || "$ENTRY" == "m12_ncu_modal.py" || "$ENTRY" == "m13_cublas_modal.py" || "$ENTRY" == "m14_modal.py" || "$ENTRY" == "m16_engine_modal.py" ]] || exit 2
# Fail closed on bounds: budget must be a finite non-negative number
# (0 = uncapped by explicit policy; nan/inf/negative are rejected here and
# again in Python), wall must be a positive bounded number of seconds.
[[ "$BUDGET" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "invalid budget: $BUDGET" >&2; exit 2; }
[[ "$WALL" =~ ^[0-9]+$ ]] && (( WALL >= 1 && WALL <= 14400 )) || { echo "invalid wall seconds: $WALL" >&2; exit 2; }
[[ "$RUN" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
LOG="/tmp/t4-optimization-$RUN.log"
test ! -e "runs/$RUN" || exit 2
# Every Modal CLI call outside the bounded `modal run` itself gets its own
# timeout so preflight/cleanup can never hang indefinitely in the trap.
modal_cli() { timeout -s TERM -k 10s 120s modal "$@"; }
# One experiment per repo checkout; don't interrupt another user's tasks.
exec 9>/tmp/t4-optimization-run.lock
flock -n 9 || { echo "experiment already active" >&2; exit 3; }
active=$(modal_cli container list --json) || exit 3
if ! python -c 'import json,sys; assert not any(c.get("app_name","").startswith("t4-optimization") for c in json.load(sys.stdin))' <<< "$active"; then
  echo "prior lab containers still active; refuse allocation" >&2
  exit 3
fi
if [[ "$IS_M12" == "1" ]]; then
  existing_volumes=$(modal_cli volume list --json) || exit 3
  if ! python -c 'import json,sys; assert all(v.get("name") != sys.argv[1] for v in json.load(sys.stdin))' "$T4_M12_VOLUME_NAME" <<< "$existing_volumes"; then
    echo "M12 temporary volume already exists; inspect/recover it before allocating" >&2
    exit 3
  fi
fi
# Delete a temporary volume only when the listing call itself succeeded AND
# proved the volume empty. A failed query is unknown state, never "empty":
# preserve the volume for recovery and leave release unverified.
delete_empty_volume() {
  local vol="$1" empty
  if ! empty=$(modal_cli volume ls "$vol" --json 2>"runs/$RUN/volume-ls-error.txt"); then
    echo "volume ls failed for $vol; preserving it for recovery" >&2
    return 1
  fi
  printf '%s\n' "$empty" >"runs/$RUN/volume-ls.json"
  if python -c 'import json,sys; assert json.load(sys.stdin)==[]' <<< "$empty"; then
    modal_cli volume delete -y "$vol" >"runs/$RUN/volume-delete-empty.txt" 2>&1 || true
  fi
}
cleanup() {
  mkdir -p "runs/$RUN"
  local id
  # The App ID comes only from this run's intent record. Never guess it from
  # log text: logs can reference other Apps, and stopping the wrong App is
  # a destructive action against unrelated work.
  id=$(python - "$RUN" <<'PY'
import json,pathlib,re,sys
p=pathlib.Path("runs")/sys.argv[1]/"intent.json"
if p.exists():
    try:
        a=json.loads(p.read_text()).get("app_id")
        if a and re.fullmatch(r"ap-[A-Za-z0-9]+",a): print(a)
    except (ValueError, OSError): pass
PY
)
  if [ -n "$id" ]; then
    echo "OWNED APP $id"
    modal_cli app stop -y "$id" >"runs/$RUN/stop.txt" 2>&1 || true
    modal_cli app info "$id" --json >"runs/$RUN/app-info.json" 2>"runs/$RUN/app-info-error.txt"
    modal_cli container list --app-id "$id" --json >"runs/$RUN/containers.json"
  fi
  modal_cli app list --json >"runs/$RUN/apps-after.json"
  modal_cli container list --json >"runs/$RUN/all-containers-after.json"
  local release_ok=0
  if [[ -n "$id" ]] && python - "$RUN" <<'PYVERIFY'
import json,pathlib,sys
p=pathlib.Path("runs")/sys.argv[1]
a=json.loads((p/"app-info.json").read_text())
c=json.loads((p/"containers.json").read_text())
allc=json.loads((p/"all-containers-after.json").read_text())
assert a["lifecycle"]["state"]=="stopped" and c==[] and allc==[],(a["lifecycle"]["state"],c,allc)
PYVERIFY
  then
    release_ok=1
  fi
  if [[ "$IS_M12" == "1" ]]; then
    local vol="$T4_M12_VOLUME_NAME"
    if [[ "$release_ok" == "1" ]]; then
      mkdir -p "runs/$RUN/modal-artifacts"
      if modal_cli volume get --force "$vol" "results/$RUN" "runs/$RUN/modal-artifacts" >"runs/$RUN/volume-get.txt" 2>&1; then
        if python - "$RUN" <<'PYMANIFEST'
import hashlib,json,pathlib,sys
root=pathlib.Path("runs")/sys.argv[1]/"modal-artifacts"/sys.argv[1]
m=json.loads((root/"manifest.json").read_text())
listed={item["path"] for item in m.get("files",[])}
for item in m.get("files",[]):
 p=root/item["path"]
 assert p.is_file() and p.stat().st_size==item["bytes"],item["path"]
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 assert h==item["sha256"],(item["path"],h,item["sha256"])
actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name!="manifest.json"}
assert actual==listed,(sorted(actual-listed),sorted(listed-actual))
print("VOLUME_ARCHIVE_VERIFIED",len(listed))
PYMANIFEST
        then
          modal_cli volume delete -y "$vol" >"runs/$RUN/volume-delete.txt" 2>&1 || true
        fi
      else
        # Image/build failures can happen before the first function writes a manifest.
        # Delete only a confirmed-empty run volume; preserve any non-empty volume for recovery.
        delete_empty_volume "$vol" || true
      fi
    else
      delete_empty_volume "$vol" || true
    fi
    modal_cli volume list --json >"runs/$RUN/volume-list-after.json"
    if [[ "$release_ok" == "1" ]] && python - "$vol" "$RUN" <<'PYVOL'
import json,sys
assert all(x.get("name")!=sys.argv[1] for x in json.load(open("runs/"+sys.argv[2]+"/volume-list-after.json")))
PYVOL
    then
      echo "VOLUME_RELEASE_VERIFIED name=$vol"
    else
      echo "VOLUME_RELEASE_UNVERIFIED name=$vol; preserve artifacts and block next GPU" >&2
      release_ok=0
    fi
  fi
  if [[ "$release_ok" == "1" ]]; then
    echo "RELEASE_VERIFIED app=$id"
  else
    echo "RELEASE_UNVERIFIED app=$id; no further GPU allocation" >&2
    return 3
  fi
}
trap 'rc=$?; cleanup || rc=3; python record_run.py "$RUN" --exit-code "$rc" || { [ "$rc" -ne 0 ] || rc=1; }; exit "$rc"' EXIT
timeout -s INT -k 30s "${WALL}s" modal run "$ENTRY" --run-id "$RUN" --budget "$BUDGET" "${ARGS[@]}" 2>&1 | tee "$LOG"
rc=$?
echo "RUN_RC=$rc"
exit "$rc"
