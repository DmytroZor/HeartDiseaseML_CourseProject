"""Tests for model loading, input validation and prediction."""

import json
import math
import unittest
from pathlib import Path
from predictor import load_model, predict, validate, FEATURES

ROOT=Path(__file__).resolve().parents[1]

class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.meta=load_model()
        cls.examples=json.loads((ROOT/'models'/'examples.json').read_text())
        cls.sample=cls.examples[0]['features']
    def test_predictions_both_classes(self):
        self.assertEqual({x['expected'] for x in self.examples},{0,1})
        for ex in self.examples:
            label,score=predict(self.model,self.meta,ex['features'])
            self.assertEqual(label,ex['expected'])
            self.assertTrue(math.isfinite(score))
    def test_order(self):
        frame=validate(dict(reversed(list(self.sample.items()))))
        self.assertEqual(tuple(frame.columns),FEATURES)
    def test_invalid_category(self):
        with self.assertRaises(ValueError): validate(dict(self.sample,cp=5))
    def test_missing_value(self):
        with self.assertRaises(ValueError): validate(dict(self.sample,thal=None))
    def test_age(self):
        with self.assertRaises(ValueError): validate(dict(self.sample,age=-1))
    def test_nan(self):
        with self.assertRaises(ValueError): validate(dict(self.sample,chol=float('nan')))
    def test_missing_feature(self):
        with self.assertRaises(ValueError): validate({k:v for k,v in self.sample.items() if k!='sex'})
    def test_absent_model(self):
        with self.assertRaises(FileNotFoundError): load_model(ROOT/'missing_model')
    def test_repeat(self):
        self.assertEqual(predict(self.model,self.meta,self.sample),predict(self.model,self.meta,self.sample))
    def test_fractional_age(self):
        with self.assertRaises(ValueError): validate(dict(self.sample,age=50.5))

if __name__=='__main__': unittest.main()
