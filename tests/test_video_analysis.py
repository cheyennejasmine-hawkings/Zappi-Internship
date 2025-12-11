import os
import sys
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
from PIL import Image
import io

# Add parent directory to Python path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from brainbox.models.object_detection import ObjectDetectorOwl, ObjectDetectorDetr
from brainbox.models.blip import BlipCaptionModel
from brainbox.models.scene_detection_model import SceneDetector
from brainbox.utils.video_helpers import read_video_data

from zappi_child_cat_adclarity_mapper import (
    VideoAnalyzer,
    VideoURLProcessor,
    classify_ads_parent_openai,
    classify_ads_child_openai
)

class TestVideoURLProcessor(unittest.TestCase):
    def setUp(self):
        self.processor = VideoURLProcessor()
        
    def test_validate_adclarity_url(self):
        test_url = "https://adclarity.com/creatives/test_video.mp4"
        is_valid, error, processed = self.processor.validate_url(test_url)
        self.assertTrue(is_valid)
        self.assertEqual(processed, "test_video.mp4")
        
    def test_validate_invalid_url(self):
        test_url = "not a url"
        is_valid, error, processed = self.processor.validate_url(test_url)
        self.assertFalse(is_valid)
        self.assertIsNotNone(error)
        self.assertIsNone(processed)
        
    def test_standardize_url(self):
        test_url = "adclarity.com/path/video.mp4"
        result = self.processor.standardize_url(test_url)
        self.assertTrue(result.startswith("https://"))
        self.assertTrue("/creatives/" in result)
        
    def test_batch_processing(self):
        urls = [
            "https://adclarity.com/creatives/valid.mp4",
            "invalid_url",
            "https://example.com/video.mp4"
        ]
        results = self.processor.preprocess_urls(urls)
        self.assertEqual(len(results), 3)
        self.assertTrue(results[urls[0]]['is_valid'])
        self.assertFalse(results[urls[1]]['is_valid'])

class TestVideoAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a simple test image
        cls.test_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        cls.test_frame[30:70, 30:70] = 255  # White square
        
    def setUp(self):
        self.analyzer = VideoAnalyzer(max_workers=2)
        
    @patch('brainbox.models.object_detection.ObjectDetectorOwl')
    @patch('brainbox.models.object_detection.ObjectDetectorDetr')
    def test_analyze_frame(self, mock_detr, mock_owl):
        # Setup mock detectors with the new API format
        mock_owl.return_value.pipeline.return_value = [
            {'name': 'person', 'score': 0.9, 'bbox': [0.5, 0.5, 0.2, 0.5]}
        ]
        mock_detr.return_value.pipeline.return_value = [
            {'name': 'car', 'score': 0.85, 'bbox': [0.3, 0.4, 0.3, 0.2]}
        ]
        
        # Test frame analysis
        results = self.analyzer.analyze_frame(self.test_frame)
        
        self.assertIn('detected_objects', results)
        self.assertIn('captions', results)
        self.assertTrue(any(obj['name'] == 'person' for obj in results['detected_objects']))
        
    def test_smart_frame_sampling(self):
        # Test short video
        short_indices = self.analyzer._smart_frame_sampling(20)
        self.assertEqual(len(short_indices), 20)
        
        # Test long video
        long_indices = self.analyzer._smart_frame_sampling(100)
        self.assertTrue(0 in long_indices)  # Has first frame
        self.assertTrue(99 in long_indices)  # Has last frame
        self.assertTrue(50 in long_indices)  # Has middle frame
        
    @patch('brainbox.utils.video_helpers.read_video_data')
    def test_analyze_video(self, mock_read_video):
        # Setup mock video data
        mock_read_video.return_value = ([self.test_frame] * 5, {'duration': 5.0})
        
        results = self.analyzer.analyze_video('test-bucket', 'test-key.mp4')
        
        self.assertIn('detected_objects', results)
        self.assertIn('scene_captions', results)
        self.assertIn('scene_changes', results)
        self.assertIn('analysis_metrics', results)
        
    def test_error_response(self):
        start_time = time.time()
        error_msg = "Test error"
        response = self.analyzer._create_error_response(error_msg, start_time)
        
        self.assertIn('error', response)
        self.assertEqual(response['error'], error_msg)
        self.assertEqual(response['analysis_metrics']['status'], 'error')

class TestClassification(unittest.TestCase):
    def setUp(self):
        # Create test DataFrame
        self.test_df = pd.DataFrame({
            'ADVERTISER_NAME': ['Test Beauty Co', 'Test Auto Inc'],
            'ADVERTISER_SECOND_CATEGORY': ['beauty and cosmetics', 'automotive'],
            'CAMPAIGN_NAME': ['Lipstick Launch', 'New Car Model'],
            'VIDEO_URL': ['https://adclarity.com/creatives/beauty.mp4', 
                         'https://adclarity.com/creatives/car.mp4']
        })
        
    @patch('zappi_child_cat_adclarity_mapper.VideoAnalyzer')
    def test_parent_classification(self, mock_analyzer):
        # Setup mock video analysis
        mock_analyzer.return_value.analyze_video.return_value = {
            'detected_objects': [{'object': 'lipstick', 'confidence': 0.9}],
            'scene_captions': [{'text': 'Person applying lipstick', 'confidence': 0.8}]
        }
        
        result_df = classify_ads_parent_openai(self.test_df)
        
        self.assertIn('PREDICTED_ZAPPI_PARENT_CATEGORY', result_df.columns)
        self.assertEqual(
            result_df.iloc[0]['PREDICTED_ZAPPI_PARENT_CATEGORY'],
            'Personal Care & Beauty'
        )
        
    def test_child_classification(self):
        # Prepare DataFrame with parent categories
        self.test_df['PREDICTED_ZAPPI_PARENT_CATEGORY'] = [
            'Personal Care & Beauty',
            'Automotive'
        ]
        
        result_df = classify_ads_child_openai(self.test_df)
        
        self.assertIn('PREDICTED_ZAPPI_CHILD_CATEGORY', result_df.columns)
        self.assertEqual(
            result_df.iloc[0]['PREDICTED_ZAPPI_CHILD_CATEGORY'],
            'Lip Care'
        )

if __name__ == '__main__':
    unittest.main()