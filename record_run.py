"""CPU-only durable closeout, independent of the GPU backend."""
import argparse
import hashlib
import json
import re
from pathlib import Path

def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None

def valid_row(row):
    if row.get("error") or row.get("full_correct") is False or row.get("sampled_correct") is False:return False
    return row.get("full_correct") is True or row.get("sampled_correct") is True or row.get("status")=="pass"

def record(root, exit_code):
    root=Path(root)
    intent=load(root/"intent.json") or {}
    info=load(root/"app-info.json") or {}
    owned=load(root/"containers.json")
    all_containers=load(root/"all-containers-after.json")
    app_id=info.get("app_id")
    account_empty = all_containers == []
    volume_name = intent.get("volume_name")
    volume_rows = load(root/"volume-list-after.json")
    volume_deleted = (not volume_name) or (isinstance(volume_rows, list)
        and all(v.get("name") != volume_name for v in volume_rows))
    released=bool(app_id and info.get("lifecycle",{}).get("state")=="stopped" and owned==[]
                  and account_empty and volume_deleted
                  and (not intent.get("app_id") or intent["app_id"]==app_id))
    result_path=root/"results.json"
    rs=load(result_path)
    final_available=isinstance(rs,list)
    if not final_available:
        result_path=root/"partial.json"; rs=load(result_path)
    entries=[t for t in rs if isinstance(t,dict)] if isinstance(rs,list) else []
    rows=[r for t in entries for r in t.get("rows",[]) if isinstance(r,dict)]
    tracks=[t.get("track") for t in entries]
    expected=intent.get("tracks",[])
    complete=bool(final_available and expected and sorted(x for x in tracks if x)==sorted(expected)
                  and all(t.get("rows") and not t.get("fatal") for t in entries)
                  and rows and all(valid_row(r) for r in rows))
    if released and complete and exit_code==0: status="microbench_complete"
    elif released and complete: status="results_complete_entrypoint_error"
    elif released: status="incomplete"
    else: status="release_unverified"
    result={
        "run_id":root.name,"exit_code":exit_code,"status":status,
        "app_id":app_id,"release_verified":released,"account_empty":account_empty,
        "volume_name":volume_name,"volume_deleted":volume_deleted,
        "expected_tracks":expected,"returned_tracks":tracks,
        "rows":len(rows),"correct_rows":sum(valid_row(r) for r in rows),
        "full_correct_rows":sum(r.get("full_correct") is True for r in rows),
        "results_file":result_path.name if result_path.is_file() else None,
        "results_sha256":hashlib.sha256(result_path.read_bytes()).hexdigest() if result_path.is_file() else None,
        "git_revision":intent.get("git_revision"),
        "estimated_resource_cost":intent.get("estimated_resource_cost"),"actual_billed_cost":None,
    }
    # Preserve partial recovery only when not identical to a valid final archive.
    part=root/"partial.json"
    if final_available and part.exists() and load(part)==rs:
        part.unlink()
    tmp=root/"closeout.tmp";tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(root/"closeout.json")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run_id");p.add_argument("--exit-code",type=int,required=True)
    a=p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",a.run_id):p.error("invalid run ID")
    result=record(Path("runs")/a.run_id,a.exit_code)
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result["status"]=="microbench_complete" else (3 if not result["release_verified"] else 1))

