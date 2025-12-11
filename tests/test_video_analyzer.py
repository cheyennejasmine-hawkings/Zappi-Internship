"""
Tests for video analysis functionality
"""
import os
import numpy as np
import pytest
from unittest.mock import Mock, patch

from video_analyzer import (
    VideoAnalyzer,
    AnalysisConfig,
    FrameAnalysis,
    VideoAnalysisResult
)

@pytest.fixture
def mock_video_data():
    """Create mock video frames and metadata"""
    frames = [
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.ones((480, 640, 3), dtype=np.uint8) * 255
    ]
    metadata = {
        'fps': 2,
        'duration': 1.0,
        'frame_count': 2,
        'width': 640,
        'height': 480
    }
    return frames, metadata

@pytest.fixture
def analyzer():
    """Create VideoAnalyzer instance with test config"""
    config = AnalysisConfig(
        detection_threshold=0.5,
        caption_threshold=0.5,
        scene_threshold=0.5,
        max_workers=2,
        fps=2
    )
    return VideoAnalyzer(config)

@pytest.fixture
def mock_owl_detector():
    """Mock Owl object detector"""
    detector = Mock()
    detector.process_image.return_value = [
        {'object_name': 'person', 'probability': 0.8},
        {'object_name': 'car', 'probability': 0.3}
    ]
    return detector

@pytest.fixture
def mock_detr_detector():
    """Mock DETR object detector"""
    detector = Mock()
    detector.process_image.return_value = [
        {'object_name': 'dog', 'probability': 0.9},
        {'object_name': 'cat', 'probability': 0.4}
    ]
    return detector

@pytest.fixture
def mock_caption_model():
    """Mock caption generator"""
    model = Mock()
    model.generate_caption.return_value = "A person walking with a dog"
    return model

@pytest.fixture
def mock_scene_detector():
    """Mock scene detector"""
    detector = Mock()
    detector.process_scene_detection.return_value = {
        0: {
            'start_time': 0.0,
            'end_time': 1.0,
            'confidence': 0.8
        }
    }
    return detector

def test_analyze_frame(analyzer, mock_owl_detector, mock_detr_detector, mock_caption_model):
    """Test frame analysis with mocked models"""
    # Setup
    analyzer.owl_detector = mock_owl_detector
    analyzer.detr_detector = mock_detr_detector
    analyzer.caption_model = mock_caption_model
    
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Execute
    result = analyzer.analyze_frame(frame, frame_index=0)
    
    # Verify
    assert isinstance(result, FrameAnalysis)
    assert len(result.detected_objects) == 2  # Only objects above threshold
    assert len(result.captions) == 1
    assert not result.errors
    
    # Check object detection results
    objects = [obj['object'] for obj in result.detected_objects]
    assert 'person' in objects
    assert 'dog' in objects
    assert 'car' not in objects  # Below threshold
    assert 'cat' not in objects  # Below threshold
    
    # Check caption
    assert result.captions[0]['text'] == "A person walking with a dog"
    assert result.captions[0]['confidence'] == 0.5

@pytest.mark.asyncio
async def test_analyze_video(
    analyzer,
    mock_video_data,
    mock_owl_detector,
    mock_detr_detector,
    mock_caption_model,
    mock_scene_detector
):
    """Test complete video analysis with mocked components"""
    # Setup
    frames, metadata = mock_video_data
    analyzer.owl_detector = mock_owl_detector
    analyzer.detr_detector = mock_detr_detector
    analyzer.caption_model = mock_caption_model
    analyzer.scene_detector = mock_scene_detector
    
    with patch('video_analyzer.read_video_data') as mock_read:
        mock_read.return_value = (frames, metadata)
        
        # Execute
        result = analyzer.analyze_video('test-bucket', 'test-key.mp4')
        
        # Verify
        assert isinstance(result, VideoAnalysisResult)
        assert not result.errors
        assert len(result.detected_objects) > 0
        assert len(result.scene_captions) > 0
        assert len(result.scene_changes) > 0
        assert result.metadata == metadata
        
        # Check metrics
        assert 'total_duration' in result.metrics
        assert 'avg_frame_time' in result.metrics
        assert 'avg_detection_confidence' in result.metrics
        assert result.metrics['processed_frames'] == len(frames)

def test_error_handling(analyzer):
    """Test error handling for invalid video"""
    with patch('video_analyzer.read_video_data') as mock_read:
        mock_read.return_value = ([], {})
        
        # Execute
        result = analyzer.analyze_video('test-bucket', 'invalid.mp4')
        
        # Verify
        assert isinstance(result, VideoAnalysisResult)
        assert result.errors
        assert not result.detected_objects
        assert 'status' in result.metrics
        assert result.metrics['status'] == 'error'

def test_smart_frame_sampling(analyzer):
    """Test frame sampling logic"""
    # Test short video
    indices = analyzer._smart_frame_sampling(20)
    assert len(indices) == 20
    assert sorted(indices) == list(range(20))
    
    # Test medium video
    indices = analyzer._smart_frame_sampling(50)
    assert len(indices) > 20
    assert 0 in indices  # First frame
    assert 49 in indices  # Last frame
    
    # Test long video
    indices = analyzer._smart_frame_sampling(100)
    assert len(indices) > 30
    assert 0 in indices  # First frame
    assert 99 in indices  # Last frame
    assert 50 in indices  # Middle frame

def test_ocr_integration(analyzer):
    """Test OCR functionality when available"""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Test with OCR available
    analyzer.ocr_available = True
    analyzer.pytesseract = Mock()
    analyzer.pytesseract.image_to_string.return_value = "Sample text"
    
    result = analyzer.analyze_frame(frame, frame_index=0)
    assert result.text_content == "Sample text"
    
    # Test with OCR unavailable
    analyzer.ocr_available = False
    result = analyzer.analyze_frame(frame, frame_index=0)
    assert result.text_content is None

def test_parallel_processing(analyzer, mock_video_data):
    """Test parallel processing of frames"""
    frames, metadata = mock_video_data
    
    with patch('video_analyzer.read_video_data') as mock_read:
        mock_read.return_value = (frames * 5, metadata)  # 10 frames
        
        # Set higher worker count
        analyzer.config.max_workers = 4
        
        # Execute
        result = analyzer.analyze_video('test-bucket', 'test.mp4')
        
        # Verify parallel processing occurred
        assert result.metrics['processed_frames'] == 10
        processing_times = result.metrics['frame_processing_times']
        
        # Check if frames were processed in parallel by comparing timestamps
        timestamps = [time for time in processing_times]
        max_overlap = sum(1 for t1, t2 in zip(timestamps, timestamps[1:])
                         if abs(t1 - t2) < 0.1)
        assert max_overlap > 0  # Should have some overlapping processing