import array
import struct
import unittest
from sm75_lab import MMA, mma_ptx, patterns, packed, gemm_inputs, fusion_ptx, transpose_ptx

class Sm75Test(unittest.TestCase):
    def test_mma_counts_and_types(self):
        for dtype,(tile,n,_,bits) in MMA.items():
            for c in (1,4):
                p=mma_ptx(dtype,c)
                self.assertEqual(p.count("mma.sync.aligned"),8)
                self.assertEqual(p.count("st.global."),n*c)
                self.assertIn(".target sm_75",p)
            for a,b in patterns(bits):
                self.assertNotEqual(sum(x*y for x,y in zip(a,b)),0)
    def test_pack(self):
        self.assertEqual(packed([1,-2,3,4],8),0x0403fe01)
        self.assertEqual(packed([1,-2,3,-4,2,-1,4,-3],4),0xd4f2c3e1)
        self.assertEqual(struct.unpack("<2e",struct.pack("<I",packed([1,-2],16))),(1,-2))
    def test_layout_and_reference(self):
        for dtype,fmt,code in (("fp16","e","f"),("int8","b","i")):
            m,n,k=4,5,8
            for trans in (0,1):
                a,b,c=gemm_inputs(m,n,k,dtype,trans)
                A=struct.unpack("<"+fmt*(m*k),a)
                B=struct.unpack("<"+fmt*(k*n),b)
                C=array.array(code);C.frombytes(c)
                for j in range(n):
                    for i in range(m):
                        self.assertEqual(C[j*m+i],sum(A[i*k+l if trans else l*m+i]*B[j*k+l] for l in range(k)))
    def test_fusion(self):
        p=fusion_ptx()
        self.assertEqual(p.count(".visible .entry"),4)
        self.assertEqual(p.count("st.global.f32"),4)

    def test_transpose_index(self):
        self.assertIn("ld.global.u8",transpose_ptx())
        for m,k in [(3,8),(7,16)]:
            a,_,_=gemm_inputs(m,1,k,"int8",0)
            b,_,_=gemm_inputs(m,1,k,"int8",1)
            out=bytes(a[(i&(k-1))*m+(i>>(k.bit_length()-1))] for i in range(m*k))
            self.assertEqual(out,b)
