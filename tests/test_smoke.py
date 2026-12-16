import unittest

from combine import pick
from prices import find
from turns import relative, scan, value


class ExtractionTests(unittest.TestCase):
    def test_numeric_price_with_short_suffix(self):
        self.assertEqual([p[0] for p in find("Отдам за 12,5к")], ["12,5к"])
        self.assertAlmostEqual(value("12,5к"), 12.5)

    def test_word_price(self):
        self.assertEqual([p[0].lower() for p in scan("Даю пятьсот тысяч рублей")], ["пятьсот тысяч рублей"])

    def test_masked_entities_are_ignored(self):
        self.assertEqual([p[0] for p in find("<PERSON_NAME-#0>, даю 5000")], ["5000"])

    def test_thousands_are_comparable(self):
        self.assertAlmostEqual(relative(1500, 1.5), 1.0)
        self.assertAlmostEqual(relative(1.5, 1500), 1.0)


class SelectionTests(unittest.TestCase):
    def test_later_reasonable_offer_wins(self):
        options = [(0.60, "40 000", 0), (0.55, "44 000", 2)]
        self.assertEqual(pick("Goods", options), "44 000")

    def test_no_small_jump_no_bonus(self):
        options = [(0.60, "100 000", 0), (0.55, "200 000", 2)]
        self.assertEqual(pick("Goods", options), "100 000")

    def test_confident_last_mention(self):
        options = [(0.40, "40 000", 0), (0.55, "44 000", 2)]
        self.assertEqual(pick("Goods", options), "44 000")

    def test_threshold_returns_none(self):
        self.assertEqual(pick("Goods", [(0.20, "40 000", 0)]), "NONE")
        self.assertEqual(pick("Goods", []), "NONE")


if __name__ == "__main__":
    unittest.main()
