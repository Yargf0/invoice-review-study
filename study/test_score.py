import unittest
from score import balances, matched, check_lines, parse, outcome


class AuditTests(unittest.TestCase):
    def test_refusals(self):
        self.assertFalse(matched(None,None))
        self.assertFalse(balances([None, 0, None]))
        self.assertIsNone(parse("tax", "0"))
        self.assertEqual(parse("tax", "0,00"),0)
        self.assertIsNone(parse("date","31.02.2025"))
        self.assertIsNone(parse("number","12345"))

    def test_shift(self):
        self.assertTrue(balances([3198207,159810,3358017]))
        self.assertEqual(check_lines([165452,1024464,2006291],3198207),"mismatch")
        self.assertEqual(check_lines([165452,1024464,2006291],3196207),"match")
        self.assertEqual(check_lines([165452,None,2006291],3196207),"missing")

    def test_exposure(self):
        order=[("x","tax"),("x","net"),("y","tax")]
        pred=dict.fromkeys(order,0)
        truth=dict.fromkeys(order,1)
        self.assertEqual(outcome(["x","y"],pred,truth,order,1)[0],[2,2,1,1])
        self.assertEqual(outcome(["x","y"],pred,truth,order,2)[0],[1,1,1,1])
        self.assertEqual(outcome(["x","y"],pred,truth,order,3)[0],[0,0,0,0])
