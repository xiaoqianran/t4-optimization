import base64
import struct
import unittest
from int4_lab import parse_fixture,dequant_reference,compare,CASES,TRACKS,as_bytes

class Int4Test(unittest.TestCase):
    def test_case_contract(self):
        self.assertEqual(set(TRACKS),{"w4a16","w4a4","pack","svd_lora"})
        for cases in CASES.values():
            for m,n,k,seed in cases:
                self.assertEqual(m%16,0)
                self.assertEqual(n%8,0)
                self.assertEqual(k%64,0)
    def test_fixture_parse(self):
        m,n,k,r,seed=16,8,64,32,75
        sizes=[m*k*2,n*k*2,k*r*2,n*r*2,m*k//2,n*k//2,
               m*(k//64)*4,n*(k//64)*4,m*n*4,m*n*4,m*r*4,m*n*4]
        raw=b"T4M11V1"+bytes([0])+struct.pack("<5I",m,n,k,r,seed)+b"".join(bytes(x) for x in sizes)
        x=parse_fixture(raw)
        self.assertEqual((x["m"],x["n"],x["k"],x["rank"]),(m,n,k,r))
        self.assertEqual(len(x["qa"]),m*k//2)
        self.assertEqual(len(x["sw"]),n*4)
        with self.assertRaises(ValueError):parse_fixture(raw+b"x")
    def test_signed_nibble_dequant(self):
        packed=bytes([0x79,0xF0,0x87,0x11])*8
        scales=struct.pack("<f",0.5)
        got=dequant_reference(packed,scales,1,64)
        values=struct.unpack("<64e",got)
        qs=[-7,7,0,-1,7,-8,1,1]*8
        self.assertEqual(list(values),[q*.5 for q in qs])
    def test_binary_artifact_normalization(self):
        self.assertEqual(as_bytes([0,1,255]),bytes([0,1,255]))
        self.assertEqual(as_bytes(bytearray([1,2])),bytes([1,2]))
        self.assertEqual(as_bytes(base64.b64encode(bytes([2,3])).decode()),bytes([2,3]))
        with self.assertRaises(TypeError):as_bytes({"not":"binary"})

    def test_full_compare_gate(self):
        ref=struct.pack("<4f",1.0,-2.0,0.0,4.0)
        self.assertTrue(compare(ref,ref)["full_correct"])
        self.assertFalse(compare(struct.pack("<4f",1.0,-2.0,0.0,4.1),ref)["full_correct"])
