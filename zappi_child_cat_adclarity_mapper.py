import numpy as np
def _sanitize_for_prompt(val):
    """Sanitize a value for prompt/JSON serialization: pd.NA, np.nan, None, empty → ''"""
    import pandas as pd, numpy as np
    if val is None:
        return ''
    if val is pd.NA:
        return ''
    if isinstance(val, float) and np.isnan(val):
        return ''
    sval = str(val)
    if sval.lower() in ('nan', 'none', 'null'):
        return ''
    return sval.strip()

# --- Child prompt columns ---
CHILD_PROMPT_COLUMNS = [
    "Brand",
    "Category",
    "Campaign",
    "Campaign text",
]

# --- Ensure logging is imported first ---
import logging
# --- Logger setup ---
logger = logging.getLogger("zappi_mapper")
logger.setLevel(logging.INFO)
if not logger.hasHandlers():
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

# --- OpenAI Auth Error fallback ---
try:
    from openai import AuthenticationError as _OpenAIAuthError
except Exception:
    _OpenAIAuthError = None

# --- Parent categories ---
ZAPPI_PARENT_CATEGORIES = [
    "Alcoholic Beverages",
    "Apparel, Footwear & Accessories",
    "Automotive",
    "Baby, Parenting & Childcare",
    "Beverages",
    "Consumer Electronics",
    "Consumer Healthcare",
    "Culture, Hobbies & Entertainment",
    "Financial Services",
    "Food",
    "Home Care",
    "Home Goods,Furnishings, Furniture & Garden",
    "Large & Small Home Appliances",
    "Office & Stationery",
    "Personal Care & Beauty",
    "Pet Care",
    "Pharmaceuticals",
    "Restaurants",
    "Retail",
    "Social Media, Apps & Entertainment (Software, Services)",
    "Telecommunications & Internet (Service Providers)",
    "Toys, Games & Sports Equipment",
    "Travel & Accommodation",
]

# --- Parent prompt columns ---
PARENT_PROMPT_COLUMNS = [
    "Brand",
    "ADVERTISER_SECOND_CATEGORY",
    "Campaign",
]

# --- Helper for column aliasing ---
LEGACY_ALIAS_MAP = {
    "ADVERTISER_NAME": "Brand",
    "ADVERTISER_SECOND_CATEGORY": "Category",
    "CAMPAIGN_NAME": "Campaign",
    "SOCIAL_CAMPAIGN_TEXT": "Campaign text",
}

def _apply_column_aliases(df):
    for legacy, source in LEGACY_ALIAS_MAP.items():
        # The original code had extraneous text here, assuming the intent was to check if an alias is needed.
        if legacy not in df.columns and source in df.columns:
            df[legacy] = df[source]
    return df # Added explicit return

from difflib import SequenceMatcher
from openai import OpenAI, APIError, APIConnectionError, Timeout
from concurrent.futures import ThreadPoolExecutor, as_completed # Added missing imports

# --- Hardcoded child category mapping ---
ZAPPI_CHILD_CATEGORIES_BY_PARENT = {
    "Alcoholic Beverages": [
        "Beer",
        "Hard Seltzers, Ciders, Flavored Malt Beverages & Pre-Mixed Cocktails",
        "Wine",
        "Low/Non Alcoholic Alternatives",
        "Spirits",
    ],
    "Beverages": [
        "Bottled / Canned Water (Still, Sparkling, Flavored, Enhanced)",
        "Carbonated Soft Drinks",
        "Energy Drinks",
        "Juices & Juice-Blends",
        "Sports & Electrolyte Drinks",
        "Dairy & Dairy Alternative Drinks",
        "Smoothies & Nutritional Shakes",
        "Tea, Iced Tea & Tea-Based Drinks",
        "Coffee, Iced Coffee & Coffee-Based Drinks",
        "Water Soluble Drink Mixes & Beverage Enhancers",
        "Hot Chocolate, Cocoa & Malted Beverages",
    ],
    "Consumer Healthcare": [
        "Cough Products",
        "Hayfever And Allergy Products",
        "Sinus And Nasal Care",
        "Vitamins, Minerals And Supplements",
        "Weight Management Aids",
        "Heartburn, Indigestion Or Acid Reflux Medication",
        "Cold And Flu Products",
        "Digestion & Gut Health Products",
        "Herbal & Natural Remedies",
        "Sports & Energy Supplements",
        "Blood Sugar & Diabetes Support",
        "Cholesterol & Heart Health Supplements",
        "Headache & Pain Relievers",
        "Muscle & Joint Care",
        "Arthritis & Inflammatory Support",
        "First Aid & Wound Care",
        "Eye Care",
        "Ear Care",
        "Oral Health",
        "Feminine Health",
        "Pregnancy & Prenatal Care",
        "Men’s Health",
        "Sexual Health and Wellbeing",
        "Sleep Aids",
    ],
    "Food": [
        "Cereal / Breakfast Bars",
        "Chilled Desserts",
        "Chocolate Or Chocolate Candy",
        "Condiments",
        "Cooking Sauces & Spice Mixes",
        "Dips",
        "Frozen Meals & Sides",
        "Gum & Mints",
        "Healthy Snacks",
        "Hot / Cold Cereal / Granola / Other Grains",
        "Ice Cream & Frozen Desserts",
        "Meat Snacks",
        "Non-Chocolate Candy",
        "Packaged Meat Products",
        "Plant Based Alternatives",
        "Protein Shakes, Bars & Powders",
        "Ready To Heat Meals And Sides",
        "Salty Snacks",
        "Sweet & Savoury Spreads",
        "Sweet Baked Snacks",
        "Dairy Products",
        "Dietary Requirements Meals & Snacks",
        "Baking Ingredients",
        "Cooking Essentials",
    ],
    "Home Care": [
        "Air Care",
        "Laundry Care",
        "Lawn & Plant Care",
        "Pest Control",
        "Surface Care",
        "Trash Bags",
        "Dish Care products",
        "Bathroom Cleaning Supplies",
        "Household Cleaning Tools",
        "Shoe & Leather Care",
        "Drain & Pipe Care",
    ],
    "Personal Care & Beauty": [
        "At Home Hair Color",
        "Body Skincare Products For Men",
        "Body Skincare Products For Women",
        "Facial Skincare",
        "Feminine Hygiene",
        "Hair Care",
        "Lip Care",
        "Personal Repellents",
        "Skincare Products For Your Body",
        "Under Arm Protection",
        "Underarm Protection For Women",
        "Oral care",
        "Dental Care",
        "Male Fragrance & Deodorants",
        "Female Fragrance & Deodorants",
        "Men's Grooming & Shaving",
        "Beard & Mustache Care",
        "Eye Makeup",
        "Makeup Removers & Cleansing Wipes",
        "Facial Makeup",
        "Hand & Foot Care",
        "Massage & Relaxation Products",
        "Male Hair Care & Styling",
        "Female Hair Care & Styling",
    ],
    "Pet Care": [
        "Cat Care",
        "Cat Food And Treats",
        "Cat Toys & Behavioural Aids",
        "Cat Grooming & Hygiene",
        "Dog Food And Treats",
        "Dog Care",
        "Dog Toys & Behavioural Aids",
        "Dog Grooming & Hygiene",
        "Pet Food And Treats",
        "Pet Furniture",
        "Pet Litter & Waste Management",
    ],
    "Restaurants": [
        "Carryout Or Delivery Fast Food",
        "Casual Dining",
        "QSR Beverages",
        "Quick Service Restaurants",
        "Cafés & Coffee Shops",
    ],
    "Retail": [
        "Home And Garden Retailers",
        "Online Grocery Delivery Services",
        "Property Search Platforms",
        "Supermarkets",
        "Apparel, Footwear & Accessories Retailers",
        "Department Stores",
        "E-Commerce Websites & Online Marketplaces",
        "Electrical Goods Retailers",
        "Health & Beauty Retailers",
        "Sports and Outdoors Retailers",
        "DIY & Hardware Stores",
        "Furniture & Home Décor Stores",
        "Pet Supply Stores",
        "Pharmacies & Drugstores",
        "Toy & Hobby Stores",
        "Meal Kit Delivery Services",
        "Specialty & Organic Food Retailers",
        "Beverage & Alcohol Delivery Services",
        "Car Dealerships & Online Auto Marketplaces",
        "Specialty Alcohol Retailers",
    ],
    "Social Media, Apps & Entertainment (Software, Services)": [
        "AI Assistants",
        "Audio Streaming Services",
        "Dating Apps",
        "Design & Efficiency Software",
        "Editing Software",
        "Food Delivery Services",
        "Ride Sharing Apps",
        "Smartphones",
        "Social Media",
        "Video Streaming Services",
        "Search Engines",
        "Antivirus Software",
        "Online Security Software",
        "Web Hosting Services",
        "Productivity Software",
        "Online Education & Courses Services",
        "Health & Fitness Apps",
        "Subscription & Membership Platforms",
        "Cloud Storage Services",
    ],
    "Telecommunications & Internet (Service Providers)": [
        "Broadband Internet",
        "Mobile Service",
        "Pay TV",
    ],
    "Travel & Accommodation": [
        "Accommodation Booking Platforms",
        "Hotels And Short Term Rentals",
        "Package Holidays",
        "Car Rental Services",
        "Bike & Scooter Rental Services",
        "Public Transit Apps & Services",
        "Airlines",
        "Tour & Activity Booking Platforms",
        "Theme Parks & Attractions",
        "Adventure & Outdoor Travel",
        "Train and Coach Travel",
    ],
    "Toys, Games & Sports Equipment": [
        "Board Games",
        "Card Games",
        "Children's Toys",
        "Sports Games Equipment",
        "Winter Sports Equipment",
        "Water Sports Equipment",
        "Fitness & Exercise Equipment",
        "Extreme & Adventure Sports Equipment",
        "Children's Educational & Learning Toys",
    ],
    "Apparel, Footwear & Accessories": [
        "Athletic, Performance, And Lifestyle Clothing",
        "Athletic, Performance, And Lifestyle Footwear",
        "Outdoor Apparel & Gear",
        "Eyewear, Jewellery & Accessories",
        "Outerwear",
        "Casual & Everyday Fashion",
        "Formal & Occasion Wear",
    ],
    "Automotive": [
        "Automobiles & Motor Vehicles",
        "Automotive Accessories",
        "Vehicle Care & Maintenance Products",
    ],
    "Baby, Parenting & Childcare": [
        "Baby/Toddler Toys & Cognitive Development Aids",
        "Baby Gear",
        "Baby/Toddler Nutrition",
    ],
    "Consumer Electronics": [
        "Headphones & Headsets",
        "Smartphones",
        "Wearable Tech",
        "Laptops & Computing",
        "PC Components & Accessories",
        "Home Security Tech",
        "Audio & Hi-Fi Equipment",
        "TV & Home Cinema Equipment",
        "Video Games Consoles",
        "Gaming Accessories",
        "Networking & Wi-Fi Equipment",
        "Cameras & Photography Equipment",
        "Smart Home Devices",
        "Printers & Office Tech",
    ],
    "Culture, Hobbies & Entertainment": [
        "Sports Entertainment",
        "Films for Theatrical Release",
        "Theater & Musicals",
        "Live Music",
        "Video Games",
        "TV Shows",
        "Books",
        "Magazines & Newspapers",
        "Podcasts, Audiobooks & Audio Entertainment",
        "Mobile Games",
        "Graphic Novels & Comics",
        "Gambling & Betting",
    ],
    "Financial Services": [
        "Car Insurance",
        "Credit Cards",
        "Credit Reports",
        "Financial Comparison Platforms",
        "Financial Services (General)",
        "Insurance (General)",
        "Investments",
        "Life Insurance",
        "Loans",
        "Mobile Payment Services",
        "Mortgages",
        "Personal Banking",
        "Pet Insurance",
        "Student Loans",
        "Tax And Accounting Services",
        "Home Insurance",
        "Private Health Insurance",
        "Savings",
        "Money Transfers",
        "Travel Insurance",
        "Retirement & Pension Plans",
    ],
    "Home Goods,Furnishings, Furniture & Garden": [
        "Cookware & Kitchenware",
        "Food Storage",
        "Reusable Beverage Containers",
        "Tableware & Dining Accessories",
        "Lighting Solutions",
        "Wall Art & Decorations",
        "Bedding & LInen",
        "Rugs, Carpets & Floor Coverings",
        "Curtains & Blinds",
        "Decorative Furniture",
        "Living Room Furniture",
        "Bedroom Furniture",
        "Dining Room Furniture",
        "Storage Furniture",
        "Outdoor & Garden Furniture",
        "Garden Tools & Accessories",
        "Grills & Outdoor Cooking",
        "Bathroom Furniture & Accessories",
    ],
    "Large & Small Home Appliances": [
        "Coffee Makers",
        "Large Cooking Appliances",
        "Refrigeration",
        "Small Kitchen Appliances",
        "Washing Machines & Dryers",
        "Air Conditioners",
        "Blenders & Food Processors",
        "Hair Dryers & Styling Tools",
        "Vacuum & Steam Cleaners",
        "Microwaves",
        "Multi-Cookers & Air Fryers",
        "Humidity Control Appliances",
    ],
    "Office & Stationery": [
        "Batteries & Charging Accessories",
        "Office Paper Products",
        "Adhesives & Fasteners",
        "Printer Ink & Toner",
        "Desk Accessories",
        "Packaging and Mailing Products",
        "Filing & Organisation Supplies",
        "Notebooks, Diairies & Pads",
        "Pens, Pencils & Markers",
    ],
    "Pharmaceuticals": [
        "Pharmaceutical Drugs",
    ],
}
import os
import re
import time
import subprocess
import tempfile
from typing import List, Optional, Dict, Any, Tuple
import pandas as pd
import cProfile
import pstats
import io

# Placeholder for missing external function read_video_data, needed by VideoAnalyzer
def read_video_data(video_url: str, fps: int = 1) -> Tuple[List[Any], Dict[str, Any]]:
    # Mock implementation for direct video_url
    if not video_url or video_url.strip() == "":
        return [], {}
    # Simulate frame extraction from a valid URL
    return ["frame_1", "frame_2", "frame_3"], {"duration": 3.0, "fps": fps}


class VideoAnalyzer:
    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self.logger = logging.getLogger("zappi_mapper")
        # Assume these are initialized elsewhere or mocked for now
        self.scene_detector = self # Mocking detector for internal use
        self.caption_model = None
        self.detr_detector = None

    def _smart_frame_sampling(self, total_frames: int) -> List[int]:
        """
        Intelligently samples frames from video based on length
        
        Args:
            total_frames: Total number of frames in video
            
        Returns:
            List of frame indices to analyze
        """
        if total_frames <= 30:
            return list(range(total_frames))
            
        # For longer videos, sample strategically
        frame_indices = []
        
        # Always include first and last few seconds
        frame_indices.extend(range(0, 10))  # First 10 frames
        frame_indices.extend(range(total_frames - 10, total_frames))  # Last 10 frames
        
        # For very long videos, sample middle sections
        if total_frames > 60:
            # Add frames from middle section
            mid_point = total_frames // 2
            frame_indices.extend(range(mid_point - 5, mid_point + 5))
            
            # Add some frames from quarter points
            quarter = total_frames // 4
            frame_indices.extend([
                quarter - 2, quarter - 1, quarter, quarter + 1, quarter + 2,
                3 * quarter - 2, 3 * quarter - 1, 3 * quarter, 3 * quarter + 1, 3 * quarter + 2
            ])
        
        # Sort and deduplicate
        return sorted(list(set([i for i in frame_indices if 0 <= i < total_frames])))
        
    def _create_error_response(self, error_msg: str, start_time: float) -> Dict[str, Any]:
        """Creates a standardized error response"""
        return {
            'detected_objects': [],
            'scene_captions': [],
            'scene_changes': [],
            'text_content': [],
            'error': error_msg,
            'analysis_metrics': {
                'start_time': start_time,
                'end_time': time.time(),
                'status': 'error',
                'error_message': error_msg
            }
        }
        
    def _process_scene_changes(self, video_url: str) -> List[Dict[str, Any]]:
        """Processes scene changes in a video"""
        try:
            video_input, _ = read_video_data(video_url, fps=1)
            # Mocking scene detection result
            scene_data = {
                'scene_1': {'start_time': 0.0, 'end_time': 10.0, 'confidence': 0.9},
                'scene_2': {'start_time': 10.5, 'end_time': 20.0, 'confidence': 0.9}
            }
            # scene_data = self.scene_detector.process_scene_detection(video_input) # Original intended line
            
            return [
                {
                    'start_time': scene['start_time'],
                    'end_time': scene['end_time'],
                    'duration': scene['end_time'] - scene['start_time'],
                    'confidence': scene.get('confidence', 0.8)
                }
                for scene in scene_data.values()
                if scene['end_time'] - scene['start_time'] > 0.5  # Filter out very short scenes
            ]
        except Exception as e:
            self.logger.error(f"Scene change detection failed: {str(e)}")
            return []
            
    def _update_analysis_results(
        self,
        results: Dict[str, Any],
        frame_results: Dict[str, Any],
        metrics: Dict[str, Any]
    ) -> None:
        """Updates analysis results with frame results"""
        try:
            # Update metrics
            metrics['frame_processing_times'].append(frame_results['duration'])
            
            # Add objects with confidence scores
            if frame_results.get('detected_objects'):
                for obj in frame_results['detected_objects']:
                    results['detected_objects'].append(obj)
                    metrics['detection_confidences'].append(obj['confidence'])
                    metrics['total_objects_detected'] += 1
                    
            # Add captions with confidence
            if frame_results.get('captions'):
                for caption in frame_results['captions']:
                    results['scene_captions'].append(caption)
                    metrics['caption_confidences'].append(caption['confidence'])
                    
            # Add extracted text
            if frame_results.get('text_content'):
                # Assuming results['text_content'] is initialized as a set
                if 'text_content' not in results or not isinstance(results['text_content'], set):
                    results['text_content'] = set(results.get('text_content', []))
                    
                results['text_content'].add(frame_results['text_content'])
                metrics['total_text_extracted'] += 1
                
        except Exception as e:
            self.logger.error(f"Error updating analysis results: {str(e)}")
            # Continue processing despite error
            
    # Mock of analyze_frame to allow analyze_video to run
    def analyze_frame(self, frame_buffer: Any) -> Dict[str, Any]:
        """Mocks frame analysis results"""
        return {
            'duration': 0.5, 
            'detected_objects': [{'object': 'person', 'confidence': 0.8}],
            'captions': [{'text': 'A scene description', 'confidence': 0.9}],
            'text_content': 'Sample text'
        }


    def analyze_video(self, file_bucket: str, file_key: str, fps: int = 1, profile: bool = False) -> Dict[str, Any]:
        """
        Analyze video content using multiple models for object detection, captioning, and scene detection.
        
        Args:
            file_bucket: S3 bucket containing the video
            file_key: S3 key for the video file
            fps: Frames per second to analyze
            profile: If True, run cProfile and print bottleneck stats
            
        Returns:
            Dictionary containing analysis results including:
            - detected_objects: List of objects detected in the video with confidence scores
            - scene_captions: List of scene descriptions with confidence scores
            - scene_changes: List of scene change timestamps
            - text_content: Extracted text from video frames
            - analysis_metrics: Performance and quality metrics
        """
        pr = None
        if profile:
            pr = cProfile.Profile()
            pr.enable()
        
        start_time = time.time()
        self.logger.info(f"Starting video analysis for {file_bucket}/{file_key}")
        
        try:
            # Initialize analysis metrics
            metrics = {
                'start_time': start_time,
                'frame_processing_times': [],
                'detection_confidences': [],
                'caption_confidences': [],
                'processed_frames': 0,
                'total_objects_detected': 0,
                'total_text_extracted': 0
            }

            # Read video frames with enhanced error handling
            try:
                self.logger.info(f"Reading video data at {fps} fps from {file_bucket}/{file_key}")
                # Note: read_video_data is imported globally
                frame_buffers, metadata = read_video_data(file_bucket, file_key, fps=fps)

                if not frame_buffers:
                    error_msg = f"No frames extracted from {file_bucket}/{file_key}"
                    self.logger.error(error_msg)
                    return self._create_error_response(error_msg, start_time)

            except Exception as e:
                error_msg = f"Failed to read video data: {str(e)}"
                self.logger.error(error_msg)
                return self._create_error_response(error_msg, start_time)

            # Initialize results structure
            results = {
                'detected_objects': [],  # Will store objects with confidence scores
                'scene_captions': [],    # Will store captions with confidence
                'scene_changes': [],     # Will store scene transitions
                'text_content': set(),   # Will store unique text extracted from frames
                'metadata': metadata,
                'analysis_metrics': metrics
            }

            # Smart frame sampling for longer videos
            total_frames = len(frame_buffers)
            frame_indices = self._smart_frame_sampling(total_frames)
            if frame_indices:
                frame_buffers = [frame_buffers[i] for i in frame_indices]
                total_frames = len(frame_buffers)
                self.logger.info(f"Sampled {total_frames} key frames for analysis")

            # Process frames in parallel
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Assuming self.analyze_frame is defined elsewhere
                future_to_frame = {
                    executor.submit(self.analyze_frame, frame): idx
                    for idx, frame in enumerate(frame_buffers)
                }

                for future in as_completed(future_to_frame):
                    frame_idx = future_to_frame[future]
                    try:
                        frame_results = future.result()
                        self._update_analysis_results(results, frame_results, metrics)
                        metrics['processed_frames'] += 1

                        if frame_results['duration'] > 2.0:
                            self.logger.warning(
                                f"Frame {frame_idx} processing took {frame_results['duration']:.2f}s"
                            )
                    except Exception as e:
                        self.logger.error(f"Error processing frame {frame_idx}: {str(e)}")

            # Process scene changes in parallel with frame analysis
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future_scenes = executor.submit(
                        self._process_scene_changes, file_bucket, file_key
                    )
                    results['scene_changes'] = future_scenes.result()
            except Exception as e:
                self.logger.error(f"Scene change detection failed: {str(e)}")

            # Finalize metrics
            metrics['total_duration'] = time.time() - start_time
            metrics['avg_frame_time'] = np.mean(metrics['frame_processing_times']) if metrics['frame_processing_times'] else 0.0
            metrics['avg_detection_confidence'] = np.mean(metrics['detection_confidences']) if metrics['detection_confidences'] else 0.0
            metrics['avg_caption_confidence'] = np.mean(metrics['caption_confidences']) if metrics['caption_confidences'] else 0.0

            # Convert sets to lists for JSON serialization
            results['text_content'] = list(results['text_content'])
            results['detected_objects'] = sorted(
                results['detected_objects'],
                key=lambda x: x['confidence'],
                reverse=True
            )
            
            # Final update of metrics into the results dict for return
            results['analysis_metrics'].update(metrics)

            if pr:
                pr.disable()
                s = io.StringIO()
                ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
                ps.print_stats(30)
                self.logger.info("VideoAnalyzer.analyze_video cProfile stats:\n%s", s.getvalue())
            
            return results

        except Exception as e:
            if pr:
                pr.disable()
                s = io.StringIO()
                ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
                ps.print_stats(30)
                self.logger.info("VideoAnalyzer.analyze_video cProfile stats (error):\n%s", s.getvalue())
            self.logger.exception(f"Error analyzing video from {file_bucket}/{file_key}: {str(e)}")
            # Return standardized error response instead of partial result
            return self._create_error_response(str(e), start_time)

# Function that had been merged into the class method:
def _clean_model_output(text: Optional[str]) -> str:
    """
    Cleans up raw model output to extract a clean category name.
    
    Args:
        text: Raw string output from the model.
        
    Returns:
        Cleaned category string.
    """
    if text is None:
        return ""
    t = text.strip()
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        t = t[1:-1].strip()
    while t and t[-1] in ".;:":
        t = t[:-1].strip()
    return t


def _similarity(a: str, b: str) -> float:
    """Compute a normalized similarity score between two strings using SequenceMatcher.
    Returns 0.0 if either string is empty. Case-insensitive, strips whitespace.
    """
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.strip().lower(), b.strip().lower()).ratio()


def _best_fuzzy_match(candidate: str, options: List[str], threshold: float = 0.72) -> Optional[str]:
    """Return best fuzzy match for candidate within options if above threshold.
    Break ties preferring highest ratio then shortest option length (more specific).
    """
    if not candidate or not options:
        return None
    best_score = threshold
    best = None
    
    # Original logic was incomplete in the snippet; recreating standard fuzzy matching logic
    for opt in options:
        score = _similarity(candidate, opt)
        
        # Original incomplete logic:
        # if score >= best_score:
        #     if best is None or score > best_score or (score == best_score and len(opt) < len(best)):
        #         best_score = score
        #         best = opt

        if score >= best_score:
            # Check for score improvement or a tie with shorter length
            if best is None or score > best_score or (score == best_score and len(opt) < len(best)):
                best_score = score
                best = opt
    
    return best


def _format_video_analysis(video_results: Optional[Dict[str, Any]]) -> str:
    """Formats video analysis results into a semantically rich string for prompting.

    Expanded limits:
      - Up to 100 objects (deduplicated, order preserved)
      - Up to 100 captions
      - Up to 100 on-screen text snippets
      - Full audio transcript (no truncation)
    """
    if video_results is pd.NA or (isinstance(video_results, float) and pd.isna(video_results)):
        return ""
    if video_results is None or not isinstance(video_results, dict) or not video_results:
        return ""
    parts: List[str] = []
    # Objects
    detected = video_results.get('detected_objects')
    if detected and isinstance(detected, list):
        seen_objs: List[str] = []
        for item in detected:
            if isinstance(item, dict):
                token = str(item.get('object') or item.get('name') or '').strip().lower()
            else:
                token = str(item).strip().lower()
            if token and token not in seen_objs:
                seen_objs.append(token)
            if len(seen_objs) >= 100:
                break
        if seen_objs:
            parts.append(f"video_objects: {', '.join(seen_objs)}")
    # Captions
    captions_raw = video_results.get('scene_captions')
    if captions_raw and isinstance(captions_raw, list):
        cap_list: List[str] = []
        for c in captions_raw:
            txt = None
            if isinstance(c, dict):
                txt = c.get('text')
            else:
                txt = str(c)
            if txt:
                cap_list.append(_clean_model_output(txt))
            if len(cap_list) >= 100:
                break
        if cap_list:
            parts.append(f"video_captions: {' || '.join(cap_list)}")
    # Scene count
    scenes = video_results.get('scene_changes')
    if scenes and isinstance(scenes, list) and len(scenes) > 1:
        parts.append(f"video_scenes: {len(scenes)}")
    # On-screen text
    text_content = video_results.get('text_content')
    if text_content:
        txt_snips: List[str] = []
        if isinstance(text_content, list) or isinstance(text_content, set):
            for t in text_content:
                if isinstance(t, str):
                    st = t.strip()
                    if st:
                        txt_snips.append(st)
                if len(txt_snips) >= 100:
                    break
        elif isinstance(text_content, str):
            st = text_content.strip()
            if st:
                txt_snips.append(st)
        if txt_snips:
            parts.append(f"video_text: {' | '.join(txt_snips[:100])}")
    # Audio transcript (full)
    audio_tx = (
        video_results.get('audio_transcript_full')
        or video_results.get('audio_transcript')
        or video_results.get('audio_transcript_truncated')
    )
    if isinstance(audio_tx, str):
        cleaned = re.sub(r"\s+", " ", audio_tx.strip())
        if cleaned:
            parts.append(f"audio_transcript: {cleaned}")
    return " | ".join(parts)

def _get_openai_api_key() -> Optional[str]:
    """Helper to retrieve API key, assuming it's an environment variable."""
    return os.getenv('OPENAI_API_KEY')


def _combine_row_text(row: pd.Series, cols: List[str], include_video: bool = True) -> str:
    """Combines text from specified DataFrame columns into a single string for prompting.
    Always emits each requested column; if empty/missing inserts '(missing)'.
    """
    parts = []
    # Combine metadata columns
    for col in cols:
        val = row.get(col)
        # Handle different forms of missing data
        if val is None or val is pd.NA or (isinstance(val, float) and pd.isna(val)):
            val = "(missing)"
        elif isinstance(val, dict):
            # Special handling for VideoAnalysis results which are dicts
            val = _format_video_analysis(val)
        
        # Safely convert to string and strip
        sval = str(val).strip()
        
        # Only include non-empty or non-missing markers
        if sval:
            parts.append(f"{col}: {_sanitize_for_prompt(sval)}")

    # Add video analysis results if required, assuming 'VideoAnalysis' is the column key
    if include_video:
        video_col = 'VideoAnalysis'
        video_data = row.get(video_col)
        video_part = _format_video_analysis(video_data)
        if video_part:
            parts.append(video_part)
            
    # If no data, include a final 'missing' to avoid empty string prompt if fallback is not used.
    if not parts:
        return "(missing)"
        
    return " | ".join(parts)


def _build_parent_prompt(combined_text: str) -> List[dict]:
    """Constructs the prompt for parent category classification."""
    system = (
        "Your task is to match ads to standardized industry categories used for ad spending analysis. "
        "Choose EXACTLY ONE parent category from the list provided that best represents "
        "the core industry or sector this advertiser belongs to. Focus on the advertiser's primary business, "
        "not just the specific product in the ad. For example, a makeup brand would be 'Personal Care & Beauty' "
        "even if advertising a specific lipstick. "
        "Consider:"
        "\n- The advertiser's primary industry/sector\n"
        "- Target market and use case\n" 
        "- Related product categories\n"
        "- Industry standard classifications\n"
        "Return only the exact category name as shown in the list."
    )
    
    parent_list = "\n".join(f"- {p}" for p in ZAPPI_PARENT_CATEGORIES)
    user = (
        f"Ad details to analyze:\n{combined_text}\n\n"
        "Based on this ad data and your expertise in industry classifications, "
        "which single parent category from the list below best represents this advertiser's core industry?\n\n"
        f"{parent_list}\n\n"
        "Return only the exact category name."
    )
    # Sanitize all fields in prompt
    return [
        {"role": "system", "content": _sanitize_for_prompt(system)},
        {"role": "user", "content": _sanitize_for_prompt(user)}
    ]


def _auto_generate_child_definitions() -> Dict[str, str]:
    """Generates simple placeholder definitions for child categories to use in prompts."""
    all_children = set()
    for v in ZAPPI_CHILD_CATEGORIES_BY_PARENT.values():
        all_children.update(v)
    definitions = {}
    for cat in all_children:
        name = cat.strip()
        if 'Food' in name or 'Treats' in name:
            definitions[name] = f"Products for feeding or rewarding pets, such as {name.lower()}."
        elif 'Care' in name:
            definitions[name] = f"Products or services related to the care, maintenance, or wellbeing of {name.lower().replace('care','').strip()}."
        elif 'Insurance' in name:
            definitions[name] = f"Insurance products or services for {name.lower().replace('insurance','').strip()}."
        elif 'Apparel' in name or 'Clothing' in name:
            definitions[name] = f"Clothing or apparel items, including {name.lower()}."
        elif 'Footwear' in name:
            definitions[name] = f"Shoes or footwear products, including {name.lower()}."
        elif 'Drink' in name or 'Beverage' in name:
            definitions[name] = f"Liquid consumables, including {name.lower()}."
        elif 'Furniture' in name:
            definitions[name] = f"Furniture items, including {name.lower()}."
        elif 'Toy' in name or 'Games' in name:
            definitions[name] = f"Items for play or sport, including {name.lower()}."
        elif 'Retailer' in name:
            definitions[name] = f"Stores or online platforms that sell {name.lower().replace('retailer','').strip()}."
        else:
            definitions[name] = f"Specific product or service under the parent category, such as {name.lower()}."
    return definitions


def _build_child_prompt(combined_text: str, parent: str, children: List[str]) -> List[dict]:
    """Constructs the prompt for child category classification."""
    system = (
        "You are an expert ad industry analyst specializing in detailed product and service categorization. "
        "Your task is to assign the most specific subcategory to ads based on the actual product/service "
        "being advertised, not just the broader company type. "
        "\n\nFor example:"
        "\n- A bank advertising credit cards should be 'Credit Cards' not general 'Financial Services'"
        "\n- A beauty brand advertising lipstick should be 'Lip Care' not general 'Facial Makeup'"
        "\n- A pet store advertising dog food should be 'Dog Food and Treats' not general 'Pet Care'"
        "\n\nConsider:"
        "\n- The specific product/service featured in the ad"
        "\n- Target use case and consumer need"
        "\n- Product features and benefits highlighted"
        "\n- Where this fits in standard industry classifications"
        "\n\nReturn only the exact subcategory name as shown in the list."
    )
    child_definitions = _auto_generate_child_definitions()
    child_list = "\n".join(f"- {c}: {child_definitions.get(c, '')}" for c in children)
    user = (
        f"Ad content to analyze:\n{combined_text}\n\n"
        f"Parent category: {parent}\n\n"
        "Based on the specific product/service being advertised, which single subcategory from this list most precisely matches what is being promoted?\n\n"
        f"{child_list}\n\n"
        "For each subcategory, consider its conceptual definition and typical products/services. "
        "If the ad matches a definition closely, select that subcategory even if the wording differs. "
        "Return only the exact subcategory name from the list above."
    )
    # Sanitize all fields in prompt
    return [
        {"role": "system", "content": _sanitize_for_prompt(system)},
        {"role": "user", "content": _sanitize_for_prompt(user)}
    ]


def _build_child_prompt_multi(combined_text: str, parents: List[str], children_union: List[str], children_by_parent: Dict[str, List[str]]) -> List[dict]:
    """Constructs a child classification prompt when multiple parent candidates are ambiguous.

    Parents: ordered list of candidate parent categories (top1, top2)
    children_union: union list (deduplicated) of all child categories belonging to the candidate parents.
    children_by_parent: mapping parent -> list(children) for formatting context sections.
    """
    system = (
        "You are an expert ad industry analyst specializing in detailed product and service categorization. "
        "Parent industry classification is ambiguous (multiple plausible parents). Your task is still to assign the single most specific subcategory (child) reflecting the actual advertised product/service. "
        "Select ONLY from the provided child subcategory lists. Return only the exact subcategory name."
    )
    # Build contextual breakdown per parent
    parent_sections: List[str] = []
    for p in parents:
        kids = children_by_parent.get(p, [])
        if kids:
            kid_lines = "\n".join(f"  - {c}" for c in kids)
            parent_sections.append(f"Parent: {p}\n{kid_lines}")
        else:
            parent_sections.append(f"Parent: {p} (no children listed)")
    parent_block = "\n\n".join(parent_sections)
    child_definitions = _auto_generate_child_definitions()
    union_list_str = "\n".join(f"- {c}{': ' + child_definitions[c] if c in child_definitions else ''}" for c in children_union)
    user = (
        f"Ad content to analyze (metadata + enrichment):\n{combined_text}\n\n"
        f"Ambiguous parent candidates (do NOT return these, choose a child instead): {', '.join(parents)}\n\n"
        f"Parent candidates and their subcategories:\n{parent_block}\n\n"
        f"All candidate subcategories (deduplicated union):\n{union_list_str}\n\n"
        "For each subcategory, consider its conceptual definition and typical products/services. "
        "If the ad matches a definition closely, select that subcategory even if the wording differs. "
        "Return only the exact subcategory name from the lists above."
    )
    # Sanitize all fields in prompt
    return [
        {"role": "system", "content": _sanitize_for_prompt(system)},
        {"role": "user", "content": _sanitize_for_prompt(user)}
    ]


def _call_openai_chat_with_retries(
    messages: List[dict],
    model: str = "gpt-5-mini",
    max_retries: int = 5,
    initial_backoff: float = 1.0,
    max_backoff: float = 20.0,
    timeout: int = 30,
    max_tokens: int = 200,
    temperature: float = 0.0,
) -> str:
    """Calls the OpenAI Chat API with exponential backoff for transient errors."""
    if os.getenv('OFFLINE_CLASSIFICATION') == '1':
        # Return a placeholder string that will likely not match and trigger fallback logic
        return "OFFLINE_MODE_NO_MODEL_OUTPUT"
    api_key = _get_openai_api_key()
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set in the environment.")
    
    client = OpenAI(api_key=api_key, timeout=timeout)
    
    attempt = 0
    backoff = initial_backoff
    while True:
        try:
            # Use correct token parameter for each model
            if model.lower().startswith("gpt-5"):
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_completion_tokens=max_tokens,
                )
            else:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                )
            return resp.choices[0].message.content
        except (APIError, APIConnectionError, Exception) as e:
            attempt += 1
            if attempt > max_retries:
                logger.exception("OpenAI API failed after %d attempts: %s", attempt, str(e))
                raise
            sleep_time = min(backoff, max_backoff)
            logger.warning(
                "OpenAI API transient error (attempt %d/%d): %s. Sleeping %.1fs before retry.",
                attempt,
                max_retries,
                str(e),
                sleep_time,
            )
            time.sleep(sleep_time)
            backoff *= 2
            # Authentication errors should not be retried; downgrade gracefully if possible
            if _OpenAIAuthError and isinstance(e, _OpenAIAuthError):
                logger.error("OpenAI authentication failed: %s. Returning placeholder output for fallback.", e)
                return "AUTH_FAILED"
            # Some SDK versions raise generic Exception with 401; inspect message
            msg = str(e).lower()
            if 'incorrect api key' in msg or 'invalid_api_key' in msg or '401' in msg:
                logger.error("OpenAI authentication/authorization error detected (message: %s). Returning placeholder output for fallback.", msg)
                return "AUTH_FAILED"
            logger.exception("Unexpected error when calling OpenAI API.")


# --- Parent Classification Function ---
def classify_ads_parent_openai(ad_df: pd.DataFrame, analyze_video: bool = True, model: str = "gpt-5-mini", out_col: str = "PREDICTED_ZAPPI_PARENT_CATEGORY", disable_heuristic: bool = False, strong_thresh: float = 0.9, margin_thresh: float = 0.15, second_min: float = 0.5, use_campaign_fallback: bool = True) -> pd.DataFrame:
    """
    Classifies ad creatives into parent categories.
    
    Args:
        ad_df: DataFrame containing ad data
        analyze_video: Whether to perform video analysis for classification (currently ignored in the provided logic but kept for interface)
        model: OpenAI model to use
        out_col: Column name for the output classification
        disable_heuristic: Flag to skip pre-OpenAI heuristic matching
        strong_thresh: Minimum score for top 1 to be non-ambiguous
        margin_thresh: Maximum score difference for top 1 vs top 2 to be non-ambiguous
        second_min: Minimum score for top 2 to be considered for ambiguity check
        use_campaign_fallback: Whether to use campaign text if required metadata is missing.
    """
    if not isinstance(ad_df, pd.DataFrame):
        raise TypeError("ad_df must be a pandas DataFrame")
    
    # Apply column aliases first
    df = _apply_column_aliases(ad_df.copy(deep=True))
    
    # Initialize necessary columns if they don't exist
    for col in [out_col, 'RAW_PARENT_MODEL_OUTPUT', 'PARENT_MAPPING_REASON', 'PARENT_TOP1', 'PARENT_TOP1_SCORE', 'PARENT_TOP2', 'PARENT_TOP2_SCORE', 'PARENT_AMBIGUOUS', 'PARENT_PROMPT_TEXT']:
        if col not in df.columns:
            df[col] = pd.NA
    
    for idx, row in df.iterrows():
        try:
            matched = None
            raw_category_val = None
            reason = None
            
            # 1. Pre-classification logic (Direct Map / Heuristic)
            if 'Category' in row and not pd.isna(row['Category']) and str(row['Category']).strip():
                raw_category_val = row['Category']
            elif 'ADVERTISER_SECOND_CATEGORY' in row and not pd.isna(row['ADVERTISER_SECOND_CATEGORY']):
                raw_category_val = row['ADVERTISER_SECOND_CATEGORY']
                
            if raw_category_val is not None:
                adv_category = str(raw_category_val).strip().lower()
                adv_category_clean = adv_category.replace('–','-').replace('—','-')
                
                # Direct mappings (often for known dirty categories)
                category_mapping = {
                    'fashion and apparel': 'Apparel, Footwear & Accessories',
                    'food and drink': 'Food',
                    'beauty and cosmetics': 'Personal Care & Beauty',
                    'health': 'Consumer Healthcare',
                    'dentist and dental services': 'Consumer Healthcare',
                    'dental services': 'Consumer Healthcare',
                    'oral care': 'Consumer Healthcare',
                    'insurance': 'Financial Services',
                    'finance': 'Financial Services',
                    'financial services': 'Financial Services',
                    'computers electronics and technology': 'Consumer Electronics',
                    'web hosting': 'Telecommunications & Internet (Service Providers)',
                    'business services': 'Financial Services',
                    'home and garden': 'Home Goods,Furnishings, Furniture & Garden',
                    'pet food and supplies': 'Pet Care',
                    'travel and tourism': 'Travel & Accommodation',
                    'video games': 'Toys, Games & Sports Equipment',
                    'groceries': 'Food',
                    'restaurants and delivery': 'Restaurants',
                    'furniture': 'Home Goods,Furnishings, Furniture & Garden'
                }
                direct = category_mapping.get(adv_category_clean) or category_mapping.get(adv_category)
                
                if direct:
                    matched = direct
                    reason = f"explicit_map:{adv_category}"
                elif not disable_heuristic:
                    # Heuristic token overlap matching
                    stopwords = {'and','the','for','of','to','a','an','in','on','with','by','services','service','products','product'}
                    tokens = [t for t in adv_category_clean.replace('&',' ').replace('/',' ').split() if t and t not in stopwords and len(t) > 2]
                    best_parent = None
                    best_overlap = 0
                    for p in ZAPPI_PARENT_CATEGORIES:
                        pl = p.lower()
                        overlap = sum(1 for t in tokens if t in pl)
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_parent = p
                    
                    if best_parent and (best_overlap >= 2 or adv_category_clean in best_parent.lower() or best_parent.lower() in adv_category_clean):
                        matched = best_parent
                        reason = f"heuristic_tokens:{best_parent};overlap={best_overlap};tokens={tokens}"
                    else:
                        reason = 'no_match_pre_openai'
                else:
                    reason = 'heuristic_disabled'

            # Brand overrides if still unmatched
            if matched is None:
                brand_val = row.get('Brand') or row.get('ADVERTISER_NAME')
                if isinstance(brand_val, str):
                    bnorm = brand_val.strip().lower()
                    brand_map = {
                        'oral-b': 'Consumer Healthcare',
                        'oralb': 'Consumer Healthcare',
                        'blueland': 'Home Care',
                        'earth breeze': 'Home Care',
                        'lysol': 'Home Care',
                        'windex': 'Home Goods,Furnishings, Furniture & Garden',
                        'mrsmeyerscleanday': 'Home Goods,Furnishings, Furniture & Garden',
                        "mrs. meyer's clean day": 'Home Goods,Furnishings, Furniture & Garden'
                    }
                    bmatch = brand_map.get(bnorm)
                    if bmatch:
                        matched = bmatch
                        prev_reason = df.at[idx,'PARENT_MAPPING_REASON'] if 'PARENT_MAPPING_REASON' in df.columns and not pd.isna(df.at[idx,'PARENT_MAPPING_REASON']) else ''
                        reason = prev_reason + f"|brand_map:{bnorm}" # Append brand map reason

            # 2. OpenAI classification if still unmatched
            if matched is None:
                # Parent prompt should ONLY include mandatory metadata (no video enrichment).
                combined = _combine_row_text(row, PARENT_PROMPT_COLUMNS, include_video=False)
                
                if not combined or combined == "(missing)":
                    # Force campaign text fallback if allowed, otherwise skip
                    if use_campaign_fallback:
                        campaign_text_candidates = [
                            row.get('Campaign text'), row.get('campaign text'),
                            row.get('Campaign Text'), row.get('CAMPAIGN_TEXT'), row.get('SOCIAL_CAMPAIGN_TEXT')
                        ]
                        fallback = next((str(v).strip() for v in campaign_text_candidates if isinstance(v, str) and str(v).strip()), '')
                        if fallback:
                            combined = f"(Fallback Campaign Text Only) {fallback[:500]}"  # cap length
                            logger.info("Row %s: Using campaign text fallback for parent prompt.", idx)
                            reason = (reason or '') + '|campaign_text_fallback'
                        else:
                            df.at[idx, out_col] = "Skipped - Missing Metadata"
                            df.at[idx, 'PARENT_MAPPING_REASON'] = (reason or '') + '|skipped_missing_metadata'
                            continue
                    else:
                        df.at[idx, out_col] = "Skipped - Missing Metadata"
                        df.at[idx, 'PARENT_MAPPING_REASON'] = (reason or '') + '|skipped_missing_metadata'
                        continue
                
                # Store combined parent prompt text
                df.at[idx, 'PARENT_PROMPT_TEXT'] = combined
                messages = _build_parent_prompt(combined)
                
                # Diagnostic logging of prompts
                if os.getenv("SHOW_PROMPTS", "0") in ("1", "true", "TRUE", "yes", "on"):
                    logger.info(f"Row {idx} parent combined prompt text: {combined}")
                    try:
                        print("\n--- OPENAI PARENT PROMPT (row {} ) ---".format(idx))
                        for m in messages:
                            role = m.get('role')
                            content = m.get('content')
                            if isinstance(content, list):
                                text_fragments = [part.get('text','') for part in content if isinstance(part, dict) and part.get('type') == 'text']
                                content_preview = "\n".join(text_fragments) if text_fragments else str(content)
                            else:
                                content_preview = content
                            print(f"[{role}]\n{content_preview}\n")
                        print("--- END PARENT PROMPT ---\n")
                    except Exception:
                        logger.debug("Row %s: failed printing parent prompt for diagnostics", idx, exc_info=True)
                
                # API Call
                resp_raw = None
                try:
                    resp_raw = _call_openai_chat_with_retries(
                        messages=messages,
                        model=model,
                        max_retries=4,
                        initial_backoff=1.0,
                        max_backoff=16.0,
                        timeout=20,
                        temperature=0.0,
                    )
                except Exception as e:
                    logger.exception("Row %s: parent classification API error: %s", idx, str(e))
                    df.at[idx, out_col] = pd.NA
                    df.at[idx, 'PARENT_MAPPING_REASON'] = (reason or '') + '|api_error'
                    continue
                
                # Store raw output
                df.at[idx, 'RAW_PARENT_MODEL_OUTPUT'] = resp_raw
                pred = _clean_model_output(resp_raw)
                
                # Compute similarity scores against all parent categories
                scores: List[Tuple[str,float]] = []
                if pred:
                    for pc in ZAPPI_PARENT_CATEGORIES:
                        scores.append((pc, _similarity(pred, pc)))
                    scores.sort(key=lambda x: x[1], reverse=True)
                
                top1_cat, top1_score = (scores[0] if scores else (None, 0.0))
                top2_cat, top2_score = (scores[1] if len(scores) > 1 else (None, 0.0))
                
                if top1_cat:
                    matched = top1_cat
                    df.at[idx,'PARENT_TOP1'] = top1_cat
                    df.at[idx,'PARENT_TOP1_SCORE'] = round(top1_score,4)
                    if top2_cat:
                        df.at[idx,'PARENT_TOP2'] = top2_cat
                        df.at[idx,'PARENT_TOP2_SCORE'] = round(top2_score,4)
                    
                    # Determine ambiguity: weak absolute score OR narrow margin
                    ambiguous = (top1_score < strong_thresh) or ((top1_score - top2_score) < margin_thresh and top2_score >= second_min)
                    df.at[idx,'PARENT_AMBIGUOUS'] = bool(ambiguous)
                    
                    if not reason or str(reason).strip() == 'no_match_pre_openai':
                        reason = 'openai_scores'
                else:
                    # Fallback heuristic matching if no scores (should not happen unless pred empty)
                    # Re-run a simpler containment check
                    if pred:
                        for p in ZAPPI_PARENT_CATEGORIES:
                            if pred.lower() == p.lower() or pred.lower() in p.lower() or p.lower() in pred.lower():
                                matched = p
                                reason = 'openai_containment_fallback'
                                break
                    if matched is None:
                        # Final failure reason
                        reason = 'openai_no_match'
            
            # 3. Final Result Assignment
            df.at[idx, out_col] = matched if matched is not None else "Unable to Classify"
            df.at[idx,'PARENT_MAPPING_REASON'] = reason
            
        except Exception as e:
            logger.exception("Row %s: unexpected error: %s", idx, str(e))
            df.at[idx, out_col] = pd.NA
            df.at[idx, 'PARENT_MAPPING_REASON'] = (reason or '') + f'|error:{str(e)}'
            continue
            
    return df


def _transcribe_audio_from_url(video_url: str, max_duration_sec: int = 45) -> Optional[str]:
    """Download initial segment of video and transcribe audio using OpenAI Whisper.
    Controlled by env var ZAPPI_AUDIO_TRANSCRIBE=1. Returns None if disabled or on failure.
    Requires ffmpeg in PATH. Limits download size for cost control.
    """
    if os.getenv('ZAPPI_AUDIO_TRANSCRIBE','0') not in ('1','true','TRUE','yes','on'):
        return None
    import hashlib, os, pickle
    cache_dir = os.path.expanduser('~/.zappi_mapper_cache')
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = hashlib.md5((video_url + str(max_duration_sec)).encode()).hexdigest()
    cache_path = os.path.join(cache_dir, f'audio_{cache_key}.pkl')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                text = pickle.load(f)
            return text
        except Exception:
            pass
    api_key = _get_openai_api_key()
    if not api_key:
        return None
    try:
        import requests
        try:
            max_duration_env = int(os.getenv('ZAPPI_AUDIO_MAX_DURATION','90'))
            if max_duration_env > 0:
                max_duration_sec = min(max_duration_env, 180)
        except Exception:
            pass
        resp = requests.get(video_url, stream=True, timeout=20)
        resp.raise_for_status()
        tmp_video_fd, tmp_video_path = tempfile.mkstemp(suffix='.mp4')
        with os.fdopen(tmp_video_fd, 'wb') as vf:
            downloaded = 0
            limit_env = os.getenv('ZAPPI_AUDIO_MAX_DOWNLOAD_MB')
            if limit_env and limit_env.isdigit():
                mb = max(4, min(int(limit_env), 60))
                limit = mb * 1024 * 1024
            else:
                limit = 24 * 1024 * 1024
            for chunk in resp.iter_content(chunk_size=8192):
                if not chunk:
                    break
                vf.write(chunk)
                downloaded += len(chunk)
                if downloaded >= limit:
                    break
        tmp_audio_fd, tmp_audio_path = tempfile.mkstemp(suffix='.wav')
        os.close(tmp_audio_fd)
        cmd = [
            'ffmpeg','-y','-i', tmp_video_path,
            '-t', str(max_duration_sec),
            '-vn','-ac','1','-ar','16000','-f','wav', tmp_audio_path
        ]
        try:
            # Added check=True and stderr to DEVNULL to suppress ffmpeg output
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30)
        except Exception:
            try: os.remove(tmp_video_path)
            except Exception: pass
            return None
        try:
            client = OpenAI(api_key=api_key)
            with open(tmp_audio_path,'rb') as af:
                tx = client.audio.transcriptions.create(
                    model=os.getenv('ZAPPI_WHISPER_MODEL','whisper-1'),
                    file=af,
                    response_format='text'
                )
            text = tx if isinstance(tx, str) else getattr(tx,'text', None)
            try:
                with open(cache_path, 'wb') as f:
                    pickle.dump(text, f)
            except Exception:
                pass
            return text
        except Exception:
            return None
        finally:
            for p in (tmp_video_path, tmp_audio_path):
                try: os.remove(p)
                except Exception: pass
    except Exception:
        return None


# --- Child Classification Function ---
def classify_ads_child_openai(ad_df: pd.DataFrame, parent_col: str = "PREDICTED_ZAPPI_PARENT_CATEGORY") -> pd.DataFrame:
    """
    Classifies ad creatives into child categories based on a pre-classified parent category.
    """
    if not isinstance(ad_df, pd.DataFrame):
        raise TypeError("ad_df must be a pandas DataFrame")
        
    df = ad_df.copy(deep=True)
    df = _apply_column_aliases(df)
    
    if parent_col not in df.columns:
        # Added explicit creation of missing parent columns to avoid later errors
        for col in [parent_col, 'PARENT_AMBIGUOUS', 'PARENT_TOP2']:
            if col not in df.columns:
                df[col] = pd.NA
        logger.warning(f"Parent category column '{parent_col}' missing. Proceeding, but results may be poor for unclassified rows.")
        
    out_col = "PREDICTED_ZAPPI_CHILD_CATEGORY"
    # Initialize output and diagnostic columns
    for col in [out_col, 'CHILD_PROMPT_TEXT', 'RAW_CHILD_MODEL_OUTPUT', 'CHILD_MAPPING_REASON']:
        if col not in df.columns:
            df[col] = pd.NA

    model = os.getenv("ZAPPI_OPENAI_MODEL", "gpt-5-mini")

    # Common keywords to child category mapping (heuristic)
    keyword_to_child = {
        'lipstick': 'Lip Care',
        'mascara': 'Eye Makeup',
        'foundation': 'Facial Makeup',
        'shampoo': 'Hair Care',
        'moisturizer': 'Facial Skincare',
        'deodorant': 'Under Arm Protection',
        'antiperspirant': 'Under Arm Protection',
        'pizza': 'Carryout Or Delivery Fast Food',
        'coffee': 'Coffee, Iced Coffee & Coffee-Based Drinks',
        'jeans': 'Casual & Everyday Fashion',
        'shapewear': 'Casual & Everyday Fashion',
        'pet food': 'Pet Food And Treats',
        'dog food': 'Dog Food And Treats',
        'cat food': 'Cat Food And Treats',
        'cat litter': 'Pet Litter & Waste Management',
        'litter': 'Pet Litter & Waste Management',
        'shoes': 'Athletic, Performance, And Lifestyle Footwear',
        'snacks': 'Salty Snacks',
        'furniture': 'Living Room Furniture',
        'mattress': 'Bedroom Furniture',
        'perfume': 'Female Fragrance & Deodorants',
        'cologne': 'Male Fragrance & Deodorants',
        'fragrance': 'Female Fragrance & Deodorants',
        'aftershave': 'Male Fragrance & Deodorants',
        'insurance': 'Insurance (General)',
        'credit card': 'Credit Cards',
        'mortgage': 'Mortgages',
        'timeshare': 'Financial Services (General)',
        'laptop': 'Laptops & Computing',
        'console': 'Video Games Consoles',
        'gaming console': 'Video Games Consoles',
        'controller': 'Gaming Accessories',
        'game controller': 'Gaming Accessories',
        'smartphone': 'Smartphones',
        'headphones': 'Headphones & Headsets'
    }

    # Use ThreadPoolExecutor for concurrent processing
    def classify_row(idx_row):
        idx, row = idx_row
        # Need to cast the row to a series/dict that is safe to modify if we want to store CHILD_PROMPT_TEXT here
        # Instead, we'll return all results
        
        matched = None
        child_pred = None
        reason = None
        
        try:
            parent = row.get(parent_col, None)
            
            # Robust parent missing check (covers pd.NA, None, NaN)
            if parent is None or (isinstance(parent, float) and np.isnan(parent)) or pd.isna(parent):
                return (idx, pd.NA, None, 'parent_missing', None)
            
            parent_str = str(parent).strip()
            children_to_prompt = ZAPPI_CHILD_CATEGORIES_BY_PARENT.get(parent_str, [])
            children_union = children_to_prompt
            
            # Detect ambiguous parent scenario to broaden child candidate space
            ambiguous = False
            alt_parent = None
            if 'PARENT_AMBIGUOUS' in row:
                raw_flag = row.get('PARENT_AMBIGUOUS')
                if isinstance(raw_flag, (bool, np.bool_)):
                    ambiguous = bool(raw_flag)
                elif isinstance(raw_flag, (int, float)) and not pd.isna(raw_flag):
                    ambiguous = bool(int(raw_flag))
                elif isinstance(raw_flag, str):
                    ambiguous = raw_flag.strip().lower() in ('1','true','yes','y','t')
                
                if ambiguous:
                    alt_parent_val = row.get('PARENT_TOP2')
                    if (isinstance(alt_parent_val, str) and alt_parent_val and
                        alt_parent_val not in (parent_str, 'nan') and not pd.isna(alt_parent_val)):
                        alt_parent = alt_parent_val
                        second_children = ZAPPI_CHILD_CATEGORIES_BY_PARENT.get(alt_parent, [])
                        union = children_to_prompt[:] # Start with top1 children
                        seen = set(union)
                        for c in second_children:
                            if c not in seen:
                                seen.add(c)
                                union.append(c)
                        children_union = union
                    else:
                        ambiguous = False # Not ambiguous if there's no meaningful alt_parent

            # 1. Keyword Heuristic Match
            # Use combined_text_for_keyword for efficient checking
            combined_text_for_keyword = ' '.join([
                str(row.get(col) or row.get(LEGACY_ALIAS_MAP.get(col, '')) or '') for col in CHILD_PROMPT_COLUMNS  
                if not pd.isna(row.get(col)) or not pd.isna(row.get(LEGACY_ALIAS_MAP.get(col, '')))]
            ).lower()
            
            if combined_text_for_keyword:
                for keyword, category in keyword_to_child.items():
                    if keyword in combined_text_for_keyword and category in children_to_prompt:
                        matched = category
                        reason = f"keyword_match:{keyword}"
                        break
            
            combined_prompt_text = None
            # 2. OpenAI Classification
            if matched is None:
                combined = _combine_row_text(row, CHILD_PROMPT_COLUMNS, include_video=True)
                combined_prompt_text = combined
                if not combined or combined == "(missing)":
                    return (idx, pd.NA, None, 'child_missing_metadata', combined_prompt_text)
                
                # If original parent list is empty, use all children as an emergency fallback
                if not children_union:
                    all_children_flat = []
                    for v in ZAPPI_CHILD_CATEGORIES_BY_PARENT.values():
                        all_children_flat.extend(v)
                    children_union = sorted(list(set(all_children_flat)))
                
                if ambiguous and alt_parent:
                    messages = _build_child_prompt_multi(
                        combined_text=combined,
                        parents=[parent_str, alt_parent],
                        children_union=children_union,
                        children_by_parent={
                            parent_str: ZAPPI_CHILD_CATEGORIES_BY_PARENT.get(parent_str, []),
                            alt_parent: ZAPPI_CHILD_CATEGORIES_BY_PARENT.get(alt_parent, [])
                        }
                    )
                else:
                    messages = _build_child_prompt(combined, parent_str, children_union)
                
                resp_raw = _call_openai_chat_with_retries(
                    messages=messages,
                    model=model,
                    max_retries=4,
                    initial_backoff=1.0,
                    max_backoff=16.0,
                    timeout=25,
                    temperature=0.0,
                )
                
                child_pred = _clean_model_output(resp_raw)
                
                # Try exact/substring match on model output
                for c in children_union:
                    # Simple containment check
                    if (child_pred.lower() == c.lower() or
                        child_pred.lower() in c.lower() or
                        c.lower() in child_pred.lower()):
                        matched = c
                        reason = 'openai_exact_or_containment'
                        break
                
                if matched is None and child_pred:
                    # Fuzzy match fallback
                    fuzzy_child = _best_fuzzy_match(child_pred, children_union, threshold=0.72)
                    if fuzzy_child:
                        matched = fuzzy_child
                        reason = 'openai_fuzzy_match'

                if matched is None:
                    reason = 'openai_no_match'
            
            # Final result for the row
            final_match = matched if matched is not None else "Unable to Classify"
            return (idx, final_match, child_pred, reason, combined_prompt_text)
            
        except Exception as e:
            return (idx, pd.NA, None, f'error:{str(e)}', None)

    
    with ThreadPoolExecutor(max_workers=12) as executor:
        # Use a list for iterrows result before mapping
        results = list(executor.map(classify_row, list(df.iterrows())))
    
    # Update DataFrame with results
    for res in results:
        idx, matched, child_pred, reason, combined_prompt_text = res
        df.at[idx, out_col] = matched
        if child_pred is not None:
            df.at[idx, 'RAW_CHILD_MODEL_OUTPUT'] = child_pred
        if reason is not None:
            df.at[idx, 'CHILD_MAPPING_REASON'] = reason
        if combined_prompt_text is not None:
            df.at[idx, 'CHILD_PROMPT_TEXT'] = combined_prompt_text
            
    return df