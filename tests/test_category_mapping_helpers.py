import unittest
from category_mapping_helpers import fast_map_adclarity_category, normalize, load_alias_map

class TestCategoryMappingHelpers(unittest.TestCase):
    def setUp(self):
        self.zappi_child_map = {
            "Beauty and Cosmetics": ["Skincare", "Makeup", "Haircare"],
            "Groceries": ["Cereal", "Snacks", "Beverages"]
        }
        self.alias_map = {
            "skincare": ["skin care", "face cream"],
            "cereal": ["breakfast cereal", "grain cereal"]
        }

    def test_exact_match(self):
        result = fast_map_adclarity_category("Makeup", self.zappi_child_map)
        self.assertTrue(result.deterministic)
        self.assertEqual(result.matched, "Makeup")

    def test_alias_match(self):
        result = fast_map_adclarity_category("face cream", self.zappi_child_map, self.alias_map)
        self.assertTrue(result.deterministic)
        self.assertEqual(result.matched, "skincare")

    def test_containment_unique(self):
        result = fast_map_adclarity_category("grain cereal", self.zappi_child_map, self.alias_map)
        self.assertTrue(result.deterministic)
        self.assertEqual(result.matched, "cereal")

    def test_token_overlap(self):
        result = fast_map_adclarity_category("healthy snacks", self.zappi_child_map)
        self.assertFalse(result.deterministic)
        self.assertIn("Snacks", result.candidates)

    def test_no_match(self):
        result = fast_map_adclarity_category("unknown category", self.zappi_child_map)
        self.assertIsNone(result.matched)
        self.assertEqual(result.reason, "no_match")

    def test_normalize(self):
        self.assertEqual(normalize("Skin-Care!"), "skin care")

    def test_load_alias_map(self):
        # Should return empty if file does not exist
        self.assertEqual(load_alias_map("/tmp/nonexistent.json"), {})

if __name__ == "__main__":
    unittest.main()
