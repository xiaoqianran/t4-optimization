import base64,hashlib,io,json,unittest,zipfile
from recover_bundle import recover


def fixture(bad_manifest=False):
    f=io.BytesIO();data=b'print(1)\n'
    with zipfile.ZipFile(f,'w') as z:
        z.writestr('runner.py',data)
        z.writestr('manifest.json',json.dumps({'runner.py':'0'*64 if bad_manifest else hashlib.sha256(data).hexdigest()}))
    raw=f.getvalue()
    s='source_b64='+repr(base64.b64encode(raw).decode())+'\nraise RuntimeError("do not execute")'
    return {'cells':[{'cell_type':'code','source':s}]},raw,hashlib.sha256(raw).hexdigest()


class Tests(unittest.TestCase):
    def test_good(self):
        n,raw,h=fixture();self.assertEqual(recover(n,h),raw)
    def test_phase20_literal_decode(self):
        n,raw,h=fixture()
        n['cells'][0]['source']='bundle=base64.b64decode('+repr(base64.b64encode(raw).decode())+')\nraise RuntimeError("never execute")'
        self.assertEqual(recover(n,h),raw)
    def test_decode_dynamic_rejected(self):
        n,raw,h=fixture()
        n['cells'][0]['source']='bundle=base64.b64decode(__import__("os").getcwd())'
        with self.assertRaises(ValueError):recover(n,h)
    def test_wrong_hash(self):
        n,raw,h=fixture()
        with self.assertRaises(ValueError):recover(n,'0'*64)
    def test_bad_manifest(self):
        n,raw,h=fixture(True)
        with self.assertRaises(ValueError):recover(n,h)
    def test_not_executed(self):
        n={'cells':[{'cell_type':'code','source':'source_b64=__import__("os").getcwd()'}]}
        with self.assertRaises(ValueError):recover(n,'0'*64)

if __name__=='__main__':unittest.main()
