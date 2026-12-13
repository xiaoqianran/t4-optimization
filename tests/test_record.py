import json,tempfile,unittest
from pathlib import Path
from record_run import record

class RecordTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)
        self.put("intent.json",dict(app_id="ap-test",tracks=["a"]))
        self.put("app-info.json",dict(app_id="ap-test",lifecycle=dict(state="stopped")))
        self.put("containers.json",[]);self.put("all-containers-after.json",[])
        self.results=[dict(track="a",rows=[dict(full_correct=True)])]
        self.put("results.json",self.results)
    def tearDown(self): self.tmp.cleanup()
    def put(self,name,value): (self.p/name).write_text(json.dumps(value))
    def test_complete(self):
        self.put("partial.json",self.results)
        r=record(self.p,0)
        self.assertEqual(r["status"],"microbench_complete")
        self.assertEqual(r["full_correct_rows"],1)
        self.assertFalse((self.p/"partial.json").exists())
    def test_full_correct_without_sampled_correct(self):
        rows=[dict(full_correct=True),dict(full_correct=True)]
        self.put("results.json",[dict(track="a",rows=rows)])
        r=record(self.p,1)
        self.assertEqual(r["status"],"results_complete_entrypoint_error")
        self.assertEqual(r["correct_rows"],2)
        self.assertEqual(r["full_correct_rows"],2)
        self.assertEqual(r["exit_code"],1)

    def test_wrong_app_or_live(self):
        self.put("containers.json",[dict(container_id="ta-1")])
        self.assertFalse(record(self.p,0)["release_verified"])
        self.put("containers.json",[])
        self.put("app-info.json",dict(app_id="ap-other",lifecycle=dict(state="stopped")))
        self.assertFalse(record(self.p,0)["release_verified"])
    def test_account_not_empty_blocks_release(self):
        self.put("all-containers-after.json",[dict(container_id="other")])
        r=record(self.p,0)
        self.assertFalse(r["release_verified"])
        self.assertFalse(r["account_empty"])

    def test_volume_not_deleted_blocks_release(self):
        self.put("intent.json",dict(app_id="ap-test",tracks=["a"],volume_name="m12-test"))
        self.put("volume-list-after.json",[dict(name="m12-test")])
        r=record(self.p,0)
        self.assertFalse(r["release_verified"])
        self.assertFalse(r["volume_deleted"])
        self.put("volume-list-after.json",[])
        r=record(self.p,0)
        self.assertTrue(r["release_verified"])

    def test_incomplete(self):
        self.put("results.json",[dict(track="a",fatal="failed")])
        r=record(self.p,1)
        self.assertEqual(r["status"],"incomplete")
        self.assertTrue(r["release_verified"])

