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
[[ "$ENTRY" == "modal_lab.py" || "$ENTRY" == "native_modal.py" || "$ENTRY" == "m12_profile_modal.py" || "$ENTRY" == "m12_ncu_modal.py" ]] || exit 2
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
if [[ "$IS_M12" == "1" ]]; then
  existing_volumes=$(modal volume list --json) || exit 3
  if ! python -c 'import json,sys; assert all(v.get("name") != sys.argv[1] for v in json.load(sys.stdin))' "$T4_M12_VOLUME_NAME" <<< "$existing_volumes"; then
    echo "M12 temporary volume already exists; inspect/recover it before allocating" >&2
    exit 3
  fi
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
    ids=re.findall(r"\bap-[A-Za-z0-9]+\b",p.read_text(errors="replace"))
    if ids: print(ids[-1])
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
      if modal volume get --force "$vol" "results/$RUN" "runs/$RUN/modal-artifacts" >"runs/$RUN/volume-get.txt" 2>&1; then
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
          modal volume delete -y "$vol" >"runs/$RUN/volume-delete.txt" 2>&1 || true
        fi
      else
        # Image/build failures can happen before the first function writes a manifest.
        # Delete only a confirmed-empty run volume; preserve any non-empty volume for recovery.
        empty=$(modal volume ls "$vol" --json 2>/dev/null || echo "[]")
        if python -c 'import json,sys; assert json.load(sys.stdin)==[]' <<< "$empty"; then
          modal volume delete -y "$vol" >"runs/$RUN/volume-delete-empty.txt" 2>&1 || true
        fi
      fi
    fi
    if [[ "$release_ok" != "1" ]]; then
      empty=$(modal volume ls "$vol" --json 2>/dev/null || echo "[]")
      if python -c 'import json,sys; assert json.load(sys.stdin)==[]' <<< "$empty"; then
        modal volume delete -y "$vol" >"runs/$RUN/volume-delete-empty.txt" 2>&1 || true
      fi
    fi
    modal volume list --json >"runs/$RUN/volume-list-after.json"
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
if [[ "$IS_M12" == "1" ]]; then
  timeout -s INT -k 30s "${WALL}s" modal run "$ENTRY" --run-id "$RUN" 2>&1 | tee "$LOG"
else
  timeout -s INT -k 10s "${WALL}s" modal run "$ENTRY" --run-id "$RUN" --budget "$BUDGET" "${ARGS[@]}" 2>&1 | tee "$LOG"
fi
rc=$?
echo "RUN_RC=$rc"
exit "$rc"

