import math
import struct
import tempfile
import subprocess
import unittest
from pathlib import Path
from attention_lab import inputs,round16,compare,compile_reference,CASES,SHA

class AttentionTest(unittest.TestCase):
    def test_inputs_padding_group_mapping(self):
        case=(3,5,64,4,2,1,75)
        q,k,v=inputs(case)
        self.assertEqual(len(q),4*16*64*2)
        self.assertEqual(len(k),2*16*64*2)
        self.assertNotEqual(k,v)
        self.assertEqual((q,k,v),inputs(case))
        for head in range(4):
            self.assertEqual(q[(head*16+3)*128:(head+1)*16*128],bytes(13*128))
        self.assertEqual(round16(16),16)
        self.assertEqual(round16(17),32)

    def test_tolerance(self):
        ref=struct.pack("<3f",.5,-.25,0)
        self.assertTrue(compare(ref,ref)["full_correct"])
        self.assertFalse(compare(struct.pack("<3f",.5,-.25,.1),ref)["full_correct"])
        self.assertFalse(compare(struct.pack("<3f",math.nan,-.25,0),ref)["full_correct"])

    def test_reference_matches_independent_python(self):
        case=(3,5,16,4,2,1,5)
        q,k,d,h,g,causal,_=case
        raw=inputs(case)
        with tempfile.TemporaryDirectory() as tmp:
            e=Path(tmp)/"ref";compile_reference(e)
            got=subprocess.check_output([str(e),*map(str,case[:6])],input=b"".join(raw))
        Q,K,V=[struct.unpack("<"+"e"*(len(x)//2),x) for x in raw]
        ref=[]
        for head in range(h):
            kh=head//(h//g)
            for i in range(q):
                qi=(head*round16(q)+i)*d
                scores=[sum(Q[qi+x]*K[(kh*round16(k)+j)*d+x] for x in range(d))/math.sqrt(d) for j in range(k-q+i+1)]
                p=[math.exp(x-max(scores)) for x in scores]
                ref.extend(sum(pj*V[(kh*round16(k)+j)*d+x] for j,pj in enumerate(p))/sum(p) for x in range(d))
        actual=struct.unpack("<"+"f"*len(ref),got)
        self.assertLess(max(abs(a-b) for a,b in zip(actual,ref)),1e-7)
