import math
import struct
import unittest
from memory_lab import shared_index, transpose_ptx, transpose_ref, lds_ptx, lds_offset, lds_ref, LDS_CASES, LDS_LAYOUTS

class MemoryTest(unittest.TestCase):
    def test_bank_layout(self):
        for item in (1,4):
            for variant in ("tile","pad","xor"):
                positions=[shared_index(r,c,item,variant) for r in range(32) for c in range(32)]
                self.assertEqual(len(set(positions)),1024)
                banks=[(shared_index(r,7,item,variant)*item//4)%32 for r in range(32)]
                expected=(1 if item==4 else 4) if variant=="tile" else 32
                self.assertEqual(len(set(banks)),expected)
    def test_transpose_reference(self):
        for item in (1,4):
            m,k=3,5
            raw=bytes(range(m*k*item))
            expected=b"".join(raw[(j*m+i)*item:(j*m+i+1)*item] for i in range(m) for j in range(k))
            self.assertEqual(transpose_ref(raw,m,k,item),expected)
            self.assertEqual(transpose_ptx(item).count(".visible .entry"),4)
    def test_ldmatrix_layout_alignment(self):
        for layout in LDS_LAYOUTS:
            pos=[lds_offset(m,r,p,layout) for m in range(4) for r in range(8) for p in range(4)]
            self.assertEqual(len(set(pos)),128)
            self.assertTrue(all(0<=x<=2556 and x%4==0 for x in pos))
            self.assertTrue(all(lds_offset(m,r,0,layout)%16==0 for m in range(4) for r in range(8)))
        self.assertEqual(lds_ptx().count(".visible .entry"),len(LDS_CASES))
        self.assertEqual(lds_ptx().count("ldmatrix.sync.aligned"),4+2+5)
    def test_fragments(self):
        values=list(range(256))
        for trans in (False,True):
            words=struct.unpack("<128I",lds_ref(values,1,trans))
            for lane in range(32):
                row,pair=divmod(lane,4)
                for m in range(4):
                    a,b=(2*pair*8+row,(2*pair+1)*8+row) if trans else (row*8+2*pair,row*8+2*pair+1)
                    self.assertEqual(words[lane*4+m],(m*64+a)|((m*64+b)<<16))
