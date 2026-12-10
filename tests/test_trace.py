import unittest
from trace_conv import trace


class Geometry(unittest.TestCase):
    def test_stack(self):
        rows = trace(dict(length=32, layers=[dict(kernel=3, padding=1),
                     dict(kernel=2, stride=2), dict(kernel=3, dilation=2)]))
        self.assertEqual(rows[-1], dict(layer=3, length=12, field=12, jump=2, left=-1))

    def test_floor(self):
        self.assertEqual(trace(dict(length=6, layers=[dict(kernel=3, stride=2)]))[0]["length"], 2)

    def test_invalid(self):
        for layer in [dict(kernel=True), dict(kernel=99), dict(kernel=1, stride=0),
                      dict(kernel=2, paddding=1)]:
            with self.subTest(layer=layer), self.assertRaises(ValueError):
                trace(dict(length=4, layers=[layer]))

    def test_empty(self):
        self.assertEqual(trace(dict(length=4, layers=[])), [])
