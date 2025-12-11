"""
Video analysis module providing comprehensive video content analysis capabilities.
"""
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import time
import pytesseract
from PIL import Image
import base64

# Lazy import handling: only import OWL detector classes if enabled to avoid heavy TF dependency
from brainbox.models.object_detection import ObjectDetectorDetr
from brainbox.models.blip import BlipCaptionModel
from brainbox.models.scene_detection_model import SceneDetector
from brainbox.utils.video_helpers import read_video_data

# Initialize logging
logger = logging.getLogger(__name__)

@dataclass
class AnalysisConfig:
    """Configuration settings for video analysis"""
    detection_threshold: float = 0.7
    caption_threshold: float = 0.8
    scene_threshold: float = 0.5
    max_workers: int = 4
    fps: int = 2
    min_caption_length: int = 10
    batch_size: int = 10
    # Performance / feature flags (added by speed patch)
    enable_owl: bool = True
    enable_detr: bool = True
    enable_caption: bool = True
    enable_ocr: bool = False
    max_frames: int = 80            # Hard cap on captured frames before sampling
    target_max_dim: int = 640       # Resize longer side to this (maintain aspect)
    early_object_threshold: int = 12  # Early exit if objects reach this
    early_min_frames: int = 8         # Minimum frames before early exit considered
    caption_max_frames: int = 3       # Max frames to caption (sampling strategy)
    caption_strategy: str = "first_mid_last"  # or 'uniform'
    caption_time_budget: float = 20.0  # Seconds budget for second-phase captioning (increased for richer captions)
    lazy_caption: bool = True         # Defer caption model load until needed
    enable_subtitles: bool = True     # Targeted OCR pass to mine subtitle-like text
    subtitle_max_frames: int = 15     # Max frames to attempt subtitle OCR
    subtitle_bottom_pct: float = 0.35 # Portion of frame height from bottom to scan for subtitles

@dataclass
class FrameAnalysis:
    """Results from analyzing a single video frame"""
    detected_objects: List[Dict[str, Any]]
    captions: List[Dict[str, Any]]
    text_content: Optional[str]
    duration: float
    frame_index: int
    errors: List[str]

@dataclass
class VideoAnalysisResult:
    """Complete results from video analysis"""
    detected_objects: List[Dict[str, Any]]
    scene_captions: List[Dict[str, Any]]
    scene_changes: List[Dict[str, Any]]
    text_content: List[str]
    subtitle_lines: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    metrics: Dict[str, Any]
    errors: List[str]

class VideoAnalyzer:
    """
    Handles comprehensive video analysis including object detection,
    scene detection, caption generation, and text extraction.
    """
    
    def __init__(self, config: Optional[AnalysisConfig] = None):
        """
        Initialize the video analyzer with configuration
        
        Args:
            config: Optional analysis configuration settings
        """
        self.config = config or AnalysisConfig()
        
        # Initialize component models (conditional for speed control)
        self.owl_detector = None
        if self.config.enable_owl:
            try:
                from brainbox.models.object_detection import ObjectDetectorOwl  # defer heavy import
                default_queries = ["person", "logo", "text", "product", "screen", "vehicle"]
                self.owl_detector = ObjectDetectorOwl(text_queries=default_queries)
            except Exception as e:
                logger.warning(f"Failed to init OWL detector (lazy import): {e}")
                self.owl_detector = None

        self.detr_detector = None
        if self.config.enable_detr:
            try:
                self.detr_detector = ObjectDetectorDetr(text_queries=[])
            except Exception as e:
                logger.warning(f"Failed to init DETR detector: {e}")
                self.detr_detector = None

        self.caption_model = None
        if self.config.enable_caption and not self.config.lazy_caption:
            try:
                self.caption_model = BlipCaptionModel()
                self._maybe_upgrade_blip2_processor()
            except Exception as e:
                logger.warning(f"Failed to init caption model: {e}")
                self.caption_model = None

        try:
            self.scene_detector = SceneDetector()
        except Exception as e:
            logger.warning(f"Failed to init scene detector: {e}")
            self.scene_detector = None
        
        # Import optional OCR if available
        self.ocr_available = False
        try:
            import pytesseract
            self.pytesseract = pytesseract
            self.ocr_available = True
        except ImportError:
            logger.warning("Pytesseract not available - OCR features disabled")
    
    def analyze_frame(self, frame: np.ndarray, frame_index: int) -> FrameAnalysis:
        """
        Analyze a single frame using multiple models in parallel
        
        Args:
            frame: The frame image as numpy array
            frame_index: Index of this frame in the video
            
        Returns:
            FrameAnalysis containing detection results and metadata
        """
        start_time = time.time()
        errors = []
        
        # Optional resize for speed
        original_frame = frame
        try:
            if self.config.target_max_dim and max(frame.shape[0], frame.shape[1]) > self.config.target_max_dim:
                h, w = frame.shape[:2]
                scale = self.config.target_max_dim / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        except Exception as e:
            errors.append(f"Resize failed: {e}")
            frame = original_frame

        try:
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                futures = {}
                if self.owl_detector:
                    futures['owl'] = executor.submit(self._detect_objects_owl, frame)
                if self.detr_detector:
                    futures['detr'] = executor.submit(self._detect_objects_detr, frame)
                # Phase-based caption suppression: only allow captions in phase 2
                if (getattr(self, '_current_phase', 1) == 2 and
                    self.caption_model and getattr(self, '_caption_frame_indices', None) and frame_index in self._caption_frame_indices):
                    futures['caption'] = executor.submit(self._generate_caption, frame)
                if self.ocr_available and self.config.enable_ocr:
                    futures['ocr'] = executor.submit(self._extract_text, frame)
                
                # Collect results
                detected_objects = []
                captions = []
                text_content = None
                
                # Process object detection results
                # Handle owl detection first to ensure we get 'person' detection
                if 'owl' in futures:
                    try:
                        owl_objects = futures['owl'].result()
                        detected_objects.extend(owl_objects)
                    except Exception as e:
                        errors.append(f"Owl detection failed: {str(e)}")

                # Handle DETR detection
                if 'detr' in futures:
                    try:
                        detr_objects = futures['detr'].result()
                        detected_objects.extend(detr_objects)
                    except Exception as e:
                        errors.append(f"DETR detection failed: {str(e)}")
                
                # Process caption
                if 'caption' in futures:
                    try:
                        if caption := futures['caption'].result():
                            captions.append(caption)
                    except Exception as e:
                        errors.append(f"Caption generation failed: {str(e)}")
                
                # Process OCR
                if 'ocr' in futures and futures['ocr']:
                    try:
                        text_content = futures['ocr'].result()
                    except Exception as e:
                        errors.append(f"OCR extraction failed: {str(e)}")
                        
        except Exception as e:
            errors.append(f"Frame analysis error: {str(e)}")
            
        return FrameAnalysis(
            detected_objects=detected_objects,
            captions=captions,
            text_content=text_content,
            duration=time.time() - start_time,
            frame_index=frame_index,
            errors=errors
        )
    
    def analyze_video(
        self,
        file_bucket: str,
        file_key: str,
        fps: Optional[int] = None
    ) -> VideoAnalysisResult:
        """
        Perform comprehensive analysis on a video
        
        Args:
            file_bucket: S3 bucket containing the video
            file_key: S3 key for the video file
            fps: Optional override for frames per second to analyze
            
        Returns:
            VideoAnalysisResult containing all analysis results
        """
        start_time = time.time()
        errors = []
        
        # Initialize metrics tracking
        metrics = {
            'start_time': start_time,
            'frame_processing_times': [],
            'detection_confidences': [],
            'caption_confidences': [],
            'processed_frames': 0,
            'total_objects_detected': 0,
            'total_text_extracted': 0
        }
        
        try:
            # Read video frames
            frames, metadata = self._read_video(
                file_bucket,
                file_key,
                fps or self.config.fps
            )
            
            if not frames:
                error_msg = f"No frames extracted from {file_bucket}/{file_key}"
                logger.error(error_msg)
                return self._create_error_result(error_msg, start_time)
                
            # Sample frames for analysis
            frame_indices = self._smart_frame_sampling(len(frames))
            frames = [frames[i] for i in frame_indices]

            # Determine which sampled frame indices to caption
            self._caption_frame_indices = set()
            if self.config.enable_caption and self.caption_model:
                if frames:
                    if self.config.caption_strategy == 'first_mid_last':
                        chosen = []
                        chosen.append(0)
                        if len(frames) > 2:
                            chosen.append(len(frames)//2)
                        if len(frames) > 1:
                            chosen.append(len(frames)-1)
                        self._caption_frame_indices = set(chosen[:self.config.caption_max_frames])
                    else:  # uniform
                        step = max(1, len(frames)//self.config.caption_max_frames) if self.config.caption_max_frames else len(frames)
                        self._caption_frame_indices = set(list(range(0, len(frames), step))[:self.config.caption_max_frames])
            else:
                self._caption_frame_indices = set()
            
            # Initialize results
            results = {
                'detected_objects': [],
                'scene_captions': [],
                'scene_changes': [],
                'text_content': set(),
                'subtitle_lines': [],
                'metadata': metadata
            }
            
            # Phase 1: object detection / OCR only
            self._current_phase = 1
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                frame_futures = {
                    executor.submit(self.analyze_frame, frame, idx): idx
                    for idx, frame in enumerate(frames)
                }
                early_exit_triggered = False
                for future in as_completed(frame_futures):
                    try:
                        frame_result = future.result()
                        self._update_results(results, frame_result, metrics)
                        if frame_result.errors:
                            errors.extend(frame_result.errors)
                        if (metrics['total_objects_detected'] >= self.config.early_object_threshold and
                            metrics['processed_frames'] >= self.config.early_min_frames):
                            early_exit_triggered = True
                            logger.info("Early exit: object threshold reached (phase 1).")
                            break
                    except Exception as e:
                        frame_idx = frame_futures[future]
                        errors.append(f"Error processing frame {frame_idx}: {str(e)}")

            # Phase 2: selective captioning (if enabled and budget allows)
            if self.config.enable_caption:
                # Heuristic: if early exit and we have plenty of distinct objects, skip captions
                distinct_objects = []
                seen_do = set()
                for o in results['detected_objects']:
                    n = o.get('name') or o.get('object')
                    if n and n not in seen_do:
                        seen_do.add(n)
                        distinct_objects.append(n)
                need_captions = not (early_exit_triggered and len(distinct_objects) >= self.config.early_object_threshold)
                if need_captions:
                    # Lazy load caption model
                    if self.caption_model is None:
                        if self.config.lazy_caption:
                            try:
                                logger.info("Lazy loading caption model (phase 2)...")
                                self.caption_model = BlipCaptionModel()
                                self._maybe_upgrade_blip2_processor()
                            except Exception as e:
                                errors.append(f"Caption model load failed: {e}")
                                self.caption_model = None
                    if self.caption_model:
                        self._current_phase = 2
                        caption_start = time.time()
                        budget_hit = False
                        captions_attempted = 0
                        for idx, frame in enumerate(frames):
                            if idx not in self._caption_frame_indices:
                                continue
                            elapsed = time.time() - caption_start
                            if elapsed > self.config.caption_time_budget:
                                budget_hit = True
                                errors.append("Caption time budget exceeded; stopping caption phase after last completed frame")
                                break
                            try:
                                frame_result = self.analyze_frame(frame, idx)
                                captions_attempted += 1
                                for cap in frame_result.captions:
                                    results['scene_captions'].append(cap)
                                    metrics['caption_confidences'].append(cap['confidence'])
                            except Exception as e:
                                errors.append(f"Caption frame {idx} error: {e}")
                        # Record budget metrics
                        metrics['caption_budget_seconds'] = self.config.caption_time_budget
                        metrics['caption_elapsed_seconds'] = time.time() - caption_start
                        metrics['caption_budget_hit'] = budget_hit
                        metrics['caption_frames_attempted'] = captions_attempted
                        self._current_phase = 1
                else:
                    # Provide a lightweight pseudo-caption from most frequent objects for enrichment continuity
                    from collections import Counter
                    top_objs = [o.get('name') or o.get('object') for o in results['detected_objects'] if o.get('name') or o.get('object')]
                    if top_objs:
                        freq = Counter(top_objs)
                        common = ', '.join([name for name, _ in freq.most_common(5)])
                        pseudo = {
                            'text': f"Objects present: {common}",
                            'confidence': 0.0,
                            'pseudo': True
                        }
                        results['scene_captions'].append(pseudo)

            # Subtitle mining (independent of caption phase)
            try:
                if self.config.enable_subtitles and self.ocr_available:
                    subtitle_lines = self._mine_subtitles(frames, list(range(len(frames))))
                    if subtitle_lines:
                        results['subtitle_lines'].extend(subtitle_lines)
                        metrics['subtitle_line_count'] = len(subtitle_lines)
            except Exception as e:
                errors.append(f"Subtitle mining failed: {e}")
            
            # Process scene changes
            try:
                if self.scene_detector:
                    scene_changes = self._detect_scenes(file_bucket, file_key)
                    results['scene_changes'] = scene_changes
            except Exception as e:
                errors.append(f"Scene detection failed: {str(e)}")
            
            # Finalize metrics
            self._finalize_metrics(metrics, start_time)
            
            # Prepare final results
            return VideoAnalysisResult(
                detected_objects=sorted(
                    results['detected_objects'],
                    key=lambda x: x['score'],  # Changed from 'confidence' to 'score'
                    reverse=True
                ),
                scene_captions=results['scene_captions'],
                scene_changes=results['scene_changes'],
                text_content=list(results['text_content']),
                subtitle_lines=results.get('subtitle_lines', []),
                metadata=results['metadata'],
                metrics=metrics,
                errors=errors
            )
            
        except Exception as e:
            error_msg = f"Error analyzing video: {str(e)}"
            logger.exception(error_msg)
            return self._create_error_result(error_msg, start_time)
    
    def _detect_objects_owl(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Process frame through OWL-ViT model."""
        if not self.owl_detector:
            return []
        results = self.owl_detector.pipeline(frame)
        detections = []
        if results:
            for det in results:
                name = det.get('name') or det.get('label') or det.get('object')
                score = det.get('score')
                if name and score is not None and score >= self.config.detection_threshold:
                    detections.append({'name': name, 'object': name, 'score': score})
        return detections
    
    def _detect_objects_detr(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Process frame through detr model to detect objects."""
        if not self.detr_detector:
            return []
        results = self.detr_detector.pipeline(frame)
        detections = []

        # Process each detected object
        if results:
            for det in results:
                label = det.get('label') or det.get('name') or det.get('object')
                score = det.get('score') or det.get('confidence')
                if score is None or label is None:
                    continue
                if score > self.config.detection_threshold:
                    detections.append({
                        'name': label,
                        'object': label,
                        'score': score
                    })
        return detections
    
    def _generate_caption(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """Generate caption for a frame"""
        # Convert to PIL Image for caption model pipeline expectations
        try:
            from PIL import Image as _Img
            pil_img = _Img.fromarray(frame)
        except Exception:
            return None
        try:
            outputs = self.caption_model.pipeline(pil_img)
            # Expect list with dict containing 'beam' and 'nucleus'
            if not outputs or not isinstance(outputs, list):
                return None
            out = outputs[0]
            # Pick first beam caption if exists else first nucleus
            beam_caps = out.get('beam') if isinstance(out, dict) else None
            candidate = None
            if beam_caps and isinstance(beam_caps, list) and beam_caps:
                candidate = beam_caps[0]
            elif isinstance(out, dict):
                nuc = out.get('nucleus')
                if nuc and isinstance(nuc, list) and nuc:
                    candidate = nuc[0]
            if candidate and isinstance(candidate, str) and len(candidate.strip()) >= self.config.min_caption_length:
                return {
                    'text': candidate.strip(),
                    'confidence': self.config.caption_threshold
                }
        except Exception as e:
            logger.debug(f"Caption generation internal error: {e}")
        return None
    
    def _extract_text(self, frame: np.ndarray) -> Optional[str]:
        """Extract text from frame using OCR"""
        if not self.ocr_available:
            return None
        try:
            pil_image = Image.fromarray(frame)
            text = self.pytesseract.image_to_string(pil_image)
            return text.strip() if text else None
        except Exception as e:
            logger.warning(f"OCR extraction failed: {str(e)}")
            return None

    # -------- Helper Methods (properly at class level) -------- #
    def _read_video(
        self,
        file_bucket: str,
        file_key: str,
        fps: int
    ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """Read video frames from HTTP(S) URL or S3 bucket/key."""
        source_desc = file_key if not file_bucket else f"{file_bucket}/{file_key}"
        logger.info(f"Reading video at {fps} fps from {source_desc}")
        try:
            if (not file_bucket) and file_key.startswith(('http://', 'https://')):
                cap = cv2.VideoCapture(file_key)
                frames = []
                if not cap.isOpened():
                    raise RuntimeError("OpenCV cannot open URL video stream")
                native_fps = cap.get(cv2.CAP_PROP_FPS) or fps
                frame_interval = max(int(native_fps // fps), 1) if fps else 1
                frame_idx = 0
                first_frame_shape = None
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % frame_interval == 0:
                        frames.append(frame)
                        if first_frame_shape is None:
                            first_frame_shape = frame.shape
                        if len(frames) >= self.config.max_frames:
                            break
                    frame_idx += 1
                cap.release()
                metadata = {
                    'mode': 'http',
                    'total_frames_captured': len(frames),
                    'original_fps': native_fps,
                    'width': first_frame_shape[1] if first_frame_shape else None,
                    'height': first_frame_shape[0] if first_frame_shape else None,
                    'truncated': len(frames) >= self.config.max_frames
                }
                return frames, metadata
            else:
                frame_buffers, scene_list = read_video_data(file_bucket, file_key, fps=fps)
                decoded_frames = []
                first_frame_shape = None
                for b64buf in frame_buffers:
                    try:
                        img_bytes = base64.b64decode(b64buf)
                        np_arr = np.frombuffer(img_bytes, np.uint8)
                        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            decoded_frames.append(frame)
                            if first_frame_shape is None:
                                first_frame_shape = frame.shape
                    except Exception:
                        continue
                metadata = {
                    'mode': 's3',
                    'total_frames_captured': len(decoded_frames),
                    'scene_list_length': len(scene_list),
                    'width': first_frame_shape[1] if first_frame_shape else None,
                    'height': first_frame_shape[0] if first_frame_shape else None
                }
                return decoded_frames, metadata
        except Exception as e:
            logger.error(f"_read_video failed: {e}")
            return [], {'error': str(e)}

    def _smart_frame_sampling(self, total_frames: int) -> List[int]:
        """Intelligently sample frames from video"""
        if total_frames <= 30:
            return list(range(total_frames))
        indices = []
        indices.extend(range(0, 10))
        indices.extend(range(total_frames - 10, total_frames))
        if total_frames > 60:
            mid = total_frames // 2
            indices.extend(range(mid - 5, mid + 5))
            quarter = total_frames // 4
            indices.extend([
                quarter - 2, quarter - 1, quarter, quarter + 1, quarter + 2,
                3 * quarter - 2, 3 * quarter - 1, 3 * quarter, 3 * quarter + 1,
                3 * quarter + 2
            ])
        return sorted(set(i for i in indices if 0 <= i < total_frames))

    def _detect_scenes(
        self,
        file_bucket: str,
        file_key: str
    ) -> List[Dict[str, Any]]:
        """Detect scene changes in video (S3 path only for now)."""
        if (not file_bucket) and file_key.startswith(('http://', 'https://')):
            logger.info("Skipping scene detection for direct HTTP URL (not supported in this path)")
            return []
        video_input = self.scene_detector.read_video_data(file_bucket, file_key)
        scene_data = self.scene_detector.process_scene_detection(video_input)
        return [
            {
                'start_time': scene['start_time'],
                'end_time': scene['end_time'],
                'duration': scene['end_time'] - scene['start_time'],
                'confidence': scene.get('confidence', self.config.scene_threshold)
            }
            for scene in scene_data.values()
            if scene['end_time'] - scene['start_time'] > 0.5
        ]

    def _update_results(
        self,
        results: Dict[str, Any],
        frame_result: FrameAnalysis,
        metrics: Dict[str, Any]
    ) -> None:
        metrics['frame_processing_times'].append(frame_result.duration)
        metrics['processed_frames'] += 1
        for obj in frame_result.detected_objects:
            results['detected_objects'].append(obj)
            metrics['detection_confidences'].append(obj['score'])
            metrics['total_objects_detected'] += 1
        for caption in frame_result.captions:
            results['scene_captions'].append(caption)
            metrics['caption_confidences'].append(caption['confidence'])
        if frame_result.text_content:
            results['text_content'].add(frame_result.text_content)
            metrics['total_text_extracted'] += 1

    def _finalize_metrics(
        self,
        metrics: Dict[str, Any],
        start_time: float
    ) -> None:
        metrics.update({
            'total_duration': time.time() - start_time,
            'avg_frame_time': np.mean(metrics['frame_processing_times']) if metrics['frame_processing_times'] else 0,
            'avg_detection_confidence': np.mean(metrics['detection_confidences']) if metrics['detection_confidences'] else 0,
            'avg_caption_confidence': np.mean(metrics['caption_confidences']) if metrics['caption_confidences'] else 0
        })

    # --- BLIP-2 upgrade helper (for deprecation: expanding inputs for image tokens) --- #
    def _maybe_upgrade_blip2_processor(self) -> None:
        """Inject <image> token and resize embeddings for BLIP-2 style models if requested.

        Controlled by env var ZAPPI_UPGRADE_BLIP2=1.
        Safe to call multiple times (idempotent). Only runs if caption_model exposes a huggingface-like
        `processor` + `config.num_query_tokens` or `config` with attribute `num_query_tokens`.
        """
        if os.getenv('ZAPPI_UPGRADE_BLIP2','0') not in ('1','true','TRUE','yes','on'):
            return
        model = getattr(self, 'caption_model', None)
        if model is None:
            return
        # Attempt to locate tokenizer / config attributes
        try:
            # Some implementations may wrap HF under .model
            hf_model = getattr(model, 'model', model)
            config = getattr(hf_model, 'config', None)
            if config is None or not hasattr(config, 'num_query_tokens'):
                logger.debug("BLIP-2 upgrade skipped: config.num_query_tokens not found")
                return
            num_query_tokens = getattr(config, 'num_query_tokens')
            # Processor / tokenizer resolution
            processor = getattr(model, 'processor', None)
            tokenizer = None
            if processor is not None and hasattr(processor, 'tokenizer'):
                tokenizer = processor.tokenizer
            else:
                # Fallback: try attribute directly
                tokenizer = getattr(model, 'tokenizer', None)
            if tokenizer is None:
                logger.debug("BLIP-2 upgrade skipped: tokenizer not found")
                return
            # Already upgraded? Check for existing <image> token
            if '<image>' in tokenizer.get_vocab():
                logger.debug("BLIP-2 upgrade: <image> token already present; skipping add")
            else:
                from transformers import AddedToken  # local import to avoid heavy dependency at top
                image_token = AddedToken("<image>", normalized=False, special=True)
                tokenizer.add_tokens([image_token], special_tokens=True)
                logger.info("BLIP-2 upgrade: Added <image> token to tokenizer")
            # Align processor/query token count if processor present
            if processor is not None:
                try:
                    setattr(processor, 'num_query_tokens', num_query_tokens)
                except Exception:
                    pass
            # Resize embeddings with padding multiple (64) if method exists
            resize_fn = getattr(hf_model, 'resize_token_embeddings', None)
            if callable(resize_fn):
                try:
                    new_size = len(tokenizer)
                    resize_fn(new_size, pad_to_multiple_of=64)
                    # Record index of image token
                    if hasattr(config, 'image_token_index'):
                        setattr(config, 'image_token_index', tokenizer.convert_tokens_to_ids('<image>'))
                    else:
                        try:
                            config.image_token_index = tokenizer.convert_tokens_to_ids('<image>')
                        except Exception:
                            pass
                    logger.info("BLIP-2 upgrade: resized token embeddings to %d", new_size)
                except NotImplementedError:
                    logger.warning("BLIP-2 upgrade: resize_token_embeddings not implemented for this model")
                except Exception as e:
                    logger.warning(f"BLIP-2 upgrade: resize failed: {e}")
            else:
                logger.debug("BLIP-2 upgrade: model has no resize_token_embeddings method")
        except Exception as e:
            logger.debug(f"BLIP-2 upgrade skipped due to exception: {e}")

    # --- Subtitle (on-screen text) mining --- #
    def _mine_subtitles(
        self,
        frames: List[np.ndarray],
        frame_indices: List[int]
    ) -> List[Dict[str, Any]]:
        """Attempt to extract subtitle-like text from bottom region of sampled frames.
        Heuristics:
          - Only scan bottom subtitle_bottom_pct of frame height
          - Discard empty / low-signal lines
          - Deduplicate exact repeats
        Returns list of dicts: {text, frame_index}
        """
        if not self.config.enable_subtitles or not self.ocr_available:
            return []
        lines = []
        seen = set()
        max_frames = min(self.config.subtitle_max_frames, len(frames))
        # Uniformly sample subset of indices to limit OCR cost
        step = max(1, len(frame_indices)//max_frames) if max_frames else len(frame_indices)
        candidate_positions = frame_indices[::step][:max_frames]
        for idx in candidate_positions:
            try:
                frame = frames[idx]
            except Exception:
                continue
            h, w = frame.shape[:2]
            crop_top = int(h*(1.0 - self.config.subtitle_bottom_pct))
            if crop_top < 0 or crop_top >= h:
                continue
            region = frame[crop_top:h, 0:w]
            # Simple preprocessing: grayscale + threshold
            try:
                gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                             cv2.THRESH_BINARY, 15, 8)
            except Exception:
                thr = region
            try:
                text = self.pytesseract.image_to_string(thr)
            except Exception:
                text = ''
            if not text:
                continue
            for raw_line in text.split('\n'):
                line = raw_line.strip()
                if not line:
                    continue
                # Basic noise filtering
                if len(line) < 3:
                    continue
                if line.lower() in seen:
                    continue
                seen.add(line.lower())
                lines.append({'text': line, 'frame_index': idx})
        return lines

    def _create_error_result(
        self,
        error_msg: str,
        start_time: float
    ) -> VideoAnalysisResult:
        return VideoAnalysisResult(
            detected_objects=[],
            scene_captions=[],
            scene_changes=[],
            text_content=[],
            subtitle_lines=[],
            metadata={},
            metrics={
                'start_time': start_time,
                'end_time': time.time(),
                'status': 'error'
            },
            errors=[error_msg]
        )