import unittest
from pathlib import Path
from src.metrics import check, read, summarize


class TestPairs(unittest.TestCase):
    def setUp(self):
        self.rows = read(Path(__file__).with_name('pairs.csv'))
        self.labels = {'Cat_01':0, 'Dog_02':1}

    def validate(self):
        return check(self.rows, self.labels, ['CNN-A'])

    def test_metrics(self):
        result = summarize(self.validate(), self.labels)[0]
        for key, value in dict(acc_original=.5,acc_color=.75,flip_rate=.5,
                               delta_p_cat=.4,acc_aligned=1,acc_reversed=.5).items():
            self.assertAlmostEqual(result[key],value)

    def test_missing(self):
        self.rows.pop()
        self.assertRaises(ValueError,self.validate)

    def test_duplicate(self):
        self.rows.append(self.rows[0])
        self.assertRaises(ValueError,self.validate)

    def test_bad_values(self):
        for k,v in [('y_true','1'),('image_id','cat_01'),('p_cat','nan'),
                    ('p_cat','1.2'),('y_pred','1'),('variant','green')]:
            with self.subTest(field=k):
                old = self.rows[0][k]
                self.rows[0][k] = v
                self.assertRaises(ValueError,self.validate)
                self.rows[0][k] = old
