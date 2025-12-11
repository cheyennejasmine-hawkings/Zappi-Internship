import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from zappi_child_cat_adclarity_mapper import (
    classify_ads_parent_openai,
    classify_ads_child_openai,
    ZAPPI_PARENT_CATEGORIES,
    ZAPPI_CHILD_CATEGORIES_BY_PARENT
)

class TestClassifier(unittest.TestCase):
    def setUp(self):
        """Set up test data"""
        self.sample_df = pd.DataFrame({
            "ADVERTISER_NAME": ["Nike", "Apple", "McDonalds"],
            "ADVERTISER_SECOND_CATEGORY": ["fashion and apparel", "computers electronics and technology", "restaurants and delivery"],
            "CAMPAIGN_NAME": ["Running shoes launch", "iPhone 15 release", "Big Mac promo"],
            "SOCIAL_CAMPAIGN_TEXT": ["New running shoes", "Latest iPhone", "Try our burgers"]
        })

    @patch("openai.OpenAI")
    def test_parent_classification_with_category_mapping(self, mock_openai):
        """Test parent classification using advertiser category mapping"""
        # Set up mock OpenAI client (should not be called for these examples)
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        classified_df = classify_ads_parent_openai(self.sample_df, analyze_video=False)
        
        # Check results
        self.assertEqual(
            classified_df.loc[0, "PREDICTED_ZAPPI_PARENT_CATEGORY"],
            "Apparel, Footwear & Accessories"
        )
        self.assertEqual(
            classified_df.loc[1, "PREDICTED_ZAPPI_PARENT_CATEGORY"],
            "Consumer Electronics"
        )
        self.assertEqual(
            classified_df.loc[2, "PREDICTED_ZAPPI_PARENT_CATEGORY"],
            "Restaurants"
        )
        
        # Verify OpenAI was not called since we used category mapping
        mock_client.chat.completions.create.assert_not_called()

    @patch("openai.OpenAI")
    def test_parent_classification_with_openai(self, mock_openai):
        """Test parent classification using OpenAI API"""
        # Create sample data without mapped categories
        df = pd.DataFrame({
            "ADVERTISER_NAME": ["CustomBrand"],
            "ADVERTISER_SECOND_CATEGORY": ["unknown category"],
            "CAMPAIGN_NAME": ["Test campaign"]
        })
        
        # Set up mock OpenAI response
        mock_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices[0].message.content = "Consumer Healthcare"
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai.return_value = mock_client
        
        classified_df = classify_ads_parent_openai(df, analyze_video=False)
        
        # Check OpenAI was called
        mock_client.chat.completions.create.assert_called_once()
        
        # Check result
        self.assertEqual(
            classified_df.loc[0, "PREDICTED_ZAPPI_PARENT_CATEGORY"],
            "Consumer Healthcare"
        )

    @patch("openai.OpenAI")
    def test_child_classification(self, mock_openai):
        """Test child category classification"""
        # Create pre-classified parent data
        df = pd.DataFrame({
            "ADVERTISER_NAME": ["Nike"],
            "ADVERTISER_SECOND_CATEGORY": ["fashion and apparel"],
            "SOCIAL_CAMPAIGN_TEXT": ["New running shoes collection"],
            "PREDICTED_ZAPPI_PARENT_CATEGORY": ["Apparel, Footwear & Accessories"]
        })
        
        # Set up mock OpenAI response
        mock_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices[0].message.content = "Athletic, Performance, And Lifestyle Footwear"
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai.return_value = mock_client
        
        classified_df = classify_ads_child_openai(df)
        
        # Check result
        self.assertEqual(
            classified_df.loc[0, "PREDICTED_ZAPPI_CHILD_CATEGORY"],
            "Athletic, Performance, And Lifestyle Footwear"
        )

    def test_parent_categories_exist(self):
        """Test that all parent categories are defined"""
        self.assertTrue(len(ZAPPI_PARENT_CATEGORIES) > 0)
        for category in ZAPPI_PARENT_CATEGORIES:
            self.assertIsInstance(category, str)
            self.assertTrue(len(category) > 0)

    def test_child_categories_mapping(self):
        """Test that child categories are properly mapped to parents"""
        for parent in ZAPPI_PARENT_CATEGORIES:
            # Check each parent has child categories
            self.assertIn(
                parent,
                ZAPPI_CHILD_CATEGORIES_BY_PARENT,
                f"Parent category {parent} missing from child mapping"
            )
            children = ZAPPI_CHILD_CATEGORIES_BY_PARENT[parent]
            self.assertIsInstance(children, list)
            self.assertTrue(len(children) > 0)

    def test_invalid_parent_column(self):
        """Test handling of missing parent category column"""
        df = pd.DataFrame({"ADVERTISER_NAME": ["Test"]})
        with self.assertRaises(RuntimeError):
            classify_ads_child_openai(df, parent_col="NON_EXISTENT_COL")

if __name__ == '__main__':
    unittest.main()