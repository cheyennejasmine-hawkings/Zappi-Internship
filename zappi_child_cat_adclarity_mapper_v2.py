def _sanitize_for_prompt(val):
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

import os
import logging
import base64
from io import BytesIO
from typing import List, Dict, Any
import subprocess
import numpy as np
import pandas as pd
import concurrent.futures
import hashlib
import cProfile
import pstats
import difflib
import requests
import json
import whisper
import soundfile as sf
from PIL import Image

PARENT_CATEGORY_DEFINITIONS = {
    "Beauty and Cosmetics": "Products and services related to personal care, skincare, makeup, haircare, and beauty treatments.",
    "Fashion and Apparel": "Clothing, footwear, accessories, and style-related products for men, women, and children.",
    "Restaurants and Delivery": "Food service businesses, quick service restaurants, delivery services, and dining experiences.",
    "Pet Food and Supplies": "Products and services for pet care, including food, treats, accessories, and health products for animals.",
    "Groceries": "Retailers and products related to food, beverages, household essentials, and supermarket shopping.",
    "Computers Electronics and Technology": "Consumer electronics, computers, gadgets, software, and technology services.",
    "Home and Garden": "Home goods, furniture, decor, gardening supplies, and improvement services.",
    "Insurance": "Financial products and services for risk management, including auto, health, life, and property insurance.",
    "Business Services": "Professional services, consulting, coaching, and solutions for businesses and entrepreneurs.",
    "Video Games Consoles and Accessories": "Gaming hardware, software, accessories, and entertainment experiences.",
    "Air Travel": "Airlines, flight booking, travel packages, and related services.",
    "Automotive": "Cars, trucks, motorcycles, auto parts, accessories, and vehicle services.",
    "Alcoholic Beverages": "Beer, wine, spirits, and other alcoholic drinks and related products.",
    "Financial Services": "Banking, loans, credit cards, investment, and financial planning services.",
    "Consumer Electronics": "Devices and gadgets for personal, home, and office use, including smartphones, computers, and audio equipment.",
    "Consumer Healthcare": "Healthcare products, supplements, over-the-counter medicines, and wellness services.",
    "Culture, Hobbies & Entertainment": "Arts, music, books, movies, theater, hobbies, and entertainment experiences.",
    "Food": "Packaged foods, snacks, ingredients, and ready-to-eat meals.",
    "Home Care": "Cleaning products, home maintenance, pest control, and household care items.",
    "Home Goods, Furnishings, Furniture & Garden": "Furniture, home decor, garden supplies, and related products.",
    "Large & Small Home Appliances": "Kitchen appliances, laundry machines, and other household devices.",
    "Office & Stationery": "Office supplies, stationery, paper products, and desk accessories.",
    "Personal Care & Beauty": "Skincare, haircare, cosmetics, hygiene, and grooming products.",
    "Pharmaceuticals": "Prescription drugs, medical treatments, and pharmaceutical products.",
    "Retail": "Stores, e-commerce, supermarkets, and retail services.",
    "Social Media, Apps & Entertainment (Software, Services)": "Online platforms, social networks, apps, streaming services, and digital entertainment.",
    "Telecommunications & Internet (Service Providers)": "Internet, mobile, broadband, and telecom service providers.",
    "Toys, Games & Sports Equipment": "Toys, board games, sports gear, and recreational equipment.",
    "Travel & Accommodation": "Hotels, travel agencies, booking platforms, and vacation services."
}
def extract_frames_1fps(video_url: str, max_frames: int = 60) -> list:
    try:
        frames, _ = extract_video_frames_and_audio(video_url, fps=1)
        return frames[:max_frames]
    except Exception as e:
        logging.error(f"Frame extraction failed for video_url={video_url}: {e}")
        return []

def process_ads_in_chunks(ad_df: pd.DataFrame, parent_col: str, children_col: str, chunk_size: int = 10, debug=True):
    """
    Process ads in chunks and write separate debug JSON files for each chunk.
    """
    num_chunks = (len(ad_df) + chunk_size - 1) // chunk_size

    import hashlib
    frame_cache = {}
    transcript_cache = {}

    def cache_key(row):
        key_str = f"{row.get('video_url','')}|{row.get('Campaign text','')}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def extract_multimodal_cached(row):
        key = cache_key(row)
        if key in frame_cache and key in transcript_cache:
            frames = frame_cache[key]
            transcript = transcript_cache[key]
        else:
            frames = extract_frames_1fps(row.get('video_url',''), max_frames=8)  # Limit to 8 frames
            transcript = _transcribe_audio_from_url(row.get('video_url',''))
            frame_cache[key] = frames
            transcript_cache[key] = transcript
        return {'frames': frames, 'audio_transcript': transcript}

    def classify_batch_openai(batch_rows, batch_parents, batch_children, debug=True):
        # Batch OpenAI API call if supported (pseudo-code, actual API may differ)
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        prompts = []
        for row, parent, children in zip(batch_rows, batch_parents, batch_children):
            combined_text = f"Brand: {row.get('Brand','')}\nCampaign: {row.get('Campaign','')}\nCampaign text: {row.get('Campaign text','')}"
            multimodal = extract_multimodal_cached(row)
            prompt = _build_multimodal_prompt(
                combined_text,
                multimodal['audio_transcript'],
                multimodal['frames'],
                parent,
                children
            )
            prompts.append(prompt)
        # NOTE: OpenAI API does not natively support batch multimodal calls, so this is a placeholder for future support
        results = []
        for prompt in prompts:
            response = client.chat.completions.create(
                model="gpt-5-mini",
                messages=prompt,
                temperature=1,
            )
            results.append(response.choices[0].message.content)
        return results

    profiler = cProfile.Profile()
    profiler.enable()

    for i in range(num_chunks):
        chunk_df = ad_df.iloc[i*chunk_size:(i+1)*chunk_size]
        chunk_debugs = {}
        batch_rows, batch_parents, batch_children = [], [], []
        # Parallelize frame/audio extraction
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            multimodal_results = list(executor.map(extract_multimodal_cached, [row for idx, row in chunk_df.iterrows()]))
        for idx, row in chunk_df.iterrows():
            # ...existing parent/child assignment logic...
            # Example placeholder for parent/child assignment and debug logging
            parent_raw = row.get(parent_col, None)
            children = row.get(children_col, [])
            ambiguous = False
            low_confidence = False
            concept_score = 1.0  # Placeholder, replace with actual score logic
            # Log low-confidence if concept score is borderline
            if 0.35 < concept_score < 0.5:
                low_confidence = True
            if ambiguous or low_confidence:
                log_file = '/Users/cheyennehawkings/Documents/ambiguous_parent_assignments.log'
                with open(log_file, 'a') as logf:
                    logf.write(f"Row {row.name}: Parent='{parent_raw}', Children={children}, ConceptScore={concept_score:.2f}, Ambiguous={ambiguous}, LowConfidence={low_confidence}\n")
                # If ambiguous, revert to full Zappi child category list for OpenAI
                if ambiguous:
                    children = row[children_col] if isinstance(row[children_col], list) else []
            # classify_ad_multimodal returns result, but debug info is written inside
            result = classify_ad_multimodal(row, parent_raw, children, debug=debug)
            batch_rows.append(row)
            batch_parents.append(parent_raw)
            batch_children.append(children)
        if batch_rows:
            batch_results = classify_batch_openai(batch_rows, batch_parents, batch_children, debug=debug)
            # Optionally update chunk_debugs with batch_results
            for row, result in zip(batch_rows, batch_results):
                chunk_debugs[str(row.name)] = {'openai_response': result}
        # To aggregate, you may want to refactor classify_ad_multimodal to return debug_info
        # For now, read from the last written debug file
        debug_file = "/Users/cheyennehawkings/Documents/video_analysis_debug_report.json"
        if os.path.exists(debug_file):
            with open(debug_file, "r") as f:
                last_debug = json.load(f)
            chunk_debugs.update(last_debug)
        chunk_debug_file = f"/Users/cheyennehawkings/Documents/video_analysis_debug_report_chunk_{i+1}.json"
        with open(chunk_debug_file, "w") as f:
            json.dump(chunk_debugs, f, indent=2)
        if debug:
            if i < 1:
                print(f"[DEBUG] Wrote chunk {i+1} debug file: {chunk_debug_file}")
    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.dump_stats('/Users/cheyennehawkings/Documents/process_ads_in_chunks_profile.prof')


# --- Direct video frame and audio extraction using ffmpeg ---
def extract_video_frames_and_audio(video_url: str, fps: int = 4, sample_rate: int = 16000):
    try:
        # --- VIDEO (CPU ONLY) ---
        frames_cmd = [
            "ffmpeg", "-nostdin", "-hide_banner",
            "-i", video_url,
            f"-vf", f"fps={fps},scale=-2:256",
            "-compression_level", "0",
            "-f", "image2pipe", "-vcodec", "png", "-"
        ]
        # --- AUDIO ---
        audio_cmd = [
            "ffmpeg", "-nostdin", "-hide_banner",
            "-i", video_url, "-vn",
            "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sample_rate), "-"
        ]
        try:
            frames_process = subprocess.run(frames_cmd, capture_output=True, check=True)
        except subprocess.CalledProcessError as e:
            raise
        audio_process  = subprocess.run(audio_cmd,  capture_output=True, check=True)
        frame_bytes_list = _parse_png_frames_from_bytes(frames_process.stdout)
        audio_numpy = (np.frombuffer(audio_process.stdout, np.int16)
                         .astype(np.float32) / 32768.0)
        return frame_bytes_list, audio_numpy
    except subprocess.CalledProcessError as e:
        msg_detail = e.stderr.decode() if e.stderr else str(e)
        raise Exception(f"FFmpeg failed to extract video/audio from {video_url}: {msg_detail}")
    except Exception as e:
        raise Exception(f"Failed to extract frames and audio from {video_url}: {str(e)}")

def _parse_png_frames_from_bytes(data: bytes) -> list:
    frames = []
    pos = 0
    try:
        while pos < len(data):
            png_start = data.find(b'\x89PNG\r\n\x1a\n', pos)
            if png_start == -1:
                break
            iend_pos = data.find(b'IEND\xaeB`\x82', png_start)
            if iend_pos == -1:
                break
            png_end = iend_pos + 8
            frame_bytes = data[png_start:png_end]
            frames.append(frame_bytes)
            pos = png_end
        if not frames:
            raise Exception("No PNG frames found in video output")
        return frames
    except Exception as e:
        raise Exception(f"Failed to parse PNG frames from video data: {str(e)}")


# --- Audio transcript extraction (replace with your actual logic if needed) ---
def _transcribe_audio_from_url(video_url: str) -> str:
    try:
        from brainbox.utils.audio_helpers import read_audio_data_from_url, chunk_up_audio_file
        sr = 16000
        audio = read_audio_data_from_url(video_url, sr)
        if whisper is None:
            logging.error("Whisper is not installed. Cannot transcribe audio.")
            return ""
        audio = audio.astype(np.float32)
        # Chunk audio for long ads (e.g., 30s chunks, 10s overlap)
        chunk_length = sr * 30  # 30 seconds
        chunk_start_distance = sr * 20  # 10s overlap
        chunks = chunk_up_audio_file(audio, chunk_length, chunk_start_distance)
        # Ensure last segment is always included
        if len(audio) > 0:
            last_start = max(0, len(audio) - chunk_length)
            if len(chunks) == 0 or not np.array_equal(audio[last_start:], chunks[-1]):
                chunks.append(audio[last_start:])
        logging.info(f"Audio duration: {len(audio)/sr:.2f}s, chunk count: {len(chunks)}")
        model = whisper.load_model("base")
        transcript = ""
        import tempfile, soundfile as sf
        for idx, chunk in enumerate(chunks):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                sf.write(tmp.name, chunk, sr)
                result = model.transcribe(tmp.name)
                text = result.get("text", "")
                transcript += text.strip() + " "
        return transcript.strip()
    except Exception as e:
        logging.error(f"Audio transcription failed for {video_url}: {e}")
        return ""

# --- Encode frames for OpenAI ---
def encode_frames_to_base64(frames: List[Any]) -> List[str]:
    encoded = []
    for frame in frames:
        # If frame is bytes, convert to PIL Image
        if isinstance(frame, bytes):
            frame = Image.open(BytesIO(frame))
        elif isinstance(frame, np.ndarray):
            frame = Image.fromarray(frame)
        buffered = BytesIO()
        frame.save(buffered, format="JPEG")
        encoded.append(base64.b64encode(buffered.getvalue()).decode("utf-8"))
    return encoded

# --- Preprocessing wrapper ---
def preprocess_ad_for_multimodal(video_url: str, max_frames: int = 60) -> Dict[str, Any]:
    results = {}
    results['frames'] = extract_frames_1fps(video_url, max_frames)
    results['audio_transcript'] = _transcribe_audio_from_url(video_url)
    return results

# --- Build multimodal prompt ---
def _build_multimodal_prompt(combined_text: str, audio_transcript: str, frames: List[Any], parent: str, children: List[str]) -> List[dict]:
    system = (
        "You are an expert ad industry analyst. You will receive ad metadata, the full audio transcript, and a sequence of video frames. "
        "Use all available information to assign the most specific subcategory to the ad."
    )
    child_list = "\n".join(f"- {_sanitize_for_prompt(c)}" for c in children)
    user = (
        f"Ad content to analyze:\n{_sanitize_for_prompt(combined_text)}\n\n"
        f"Audio transcript:\n{_sanitize_for_prompt(audio_transcript)}\n\n"
        f"Parent category: {_sanitize_for_prompt(parent)}\n\n"
        "Frames: See attached images.\n\n"
        f"Which single subcategory from this list most precisely matches what is being promoted?\n\n"
        f"{child_list}\n\n"
        "Return only the exact subcategory name."
    )
    prompt = [
        {"role": "system", "content": _sanitize_for_prompt(system)},
        {"role": "user", "content": _sanitize_for_prompt(user)}
    ]
    encoded_images = encode_frames_to_base64(frames)
    for img_str in encoded_images:
        prompt.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}}]})
    return prompt

# --- Main multimodal classification function ---
def classify_ad_multimodal(row, parent, children, debug=True, return_token_usage=False):
    import json
    video_url = row.get('video_url', '')
    combined_text = (
        f"Brand: {row.get('Brand','')}\n"
        f"Campaign: {row.get('Campaign','')}\n"
        f"Campaign text: {row.get('Campaign text','')}"
    )
    def _deep_sanitize(obj):

     if isinstance(obj, dict):
        return {k: _deep_sanitize(v) for k, v in obj.items()}
     elif isinstance(obj, list):
        return [_deep_sanitize(v) for v in obj]
     elif obj is None or obj is pd.NA or (isinstance(obj, float) and np.isnan(obj)):
        return '' # Return empty string for JSON compatibility
     else:
        sval = str(obj)
        if sval.lower() in ('nan', 'none', 'null'):
            return ''
        return sval

    debug_info = _deep_sanitize({
        'video_url': video_url,
        'combined_text': combined_text,
        'parent': parent,
        'children': children,
    })
    if debug and row.name is not None and row.name < 5:
        print(f"\n[DEBUG] Processing video URL: {video_url}")

    multimodal = preprocess_ad_for_multimodal(video_url)
    debug_info['frames_extracted'] = len(multimodal['frames'])
    debug_info['audio_transcript'] = str(multimodal['audio_transcript'][:200])
    if debug and row.name is not None and row.name < 5:
        print(f"[DEBUG] Extracted {len(multimodal['frames'])} frames")
        print(f"[DEBUG] Audio transcript: {multimodal['audio_transcript'][:200]}...")

    # PATCH 4: Skip multimodal if ad is very short or transcript is empty
    skip_multimodal = False
    if len(multimodal['frames']) < 2 or not multimodal['audio_transcript'].strip():
        skip_multimodal = True
        if debug and row.name is not None and row.name < 5:
            print("[DEBUG] Skipping multimodal: too few frames or empty transcript. Using text-only prompt.")

    if skip_multimodal:
        # Build text-only prompt
        system = (
            "You are an expert ad industry analyst. You will receive ad metadata and the full audio transcript. "
            "Use all available information to assign the most specific subcategory to the ad."
        )
        child_list = "\n".join(f"- {c}" for c in children)
        user = (
            f"Ad content to analyze:\n{combined_text}\n\n"
            f"Audio transcript:\n{multimodal['audio_transcript']}\n\n"
            f"Parent category: {parent}\n\n"
            f"Which single subcategory from this list most precisely matches what is being promoted?\n\n"
            f"{child_list}\n\n"
            "Return only the exact subcategory name."
        )
        prompt = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        debug_info['prompt_system_message'] = str(prompt[0]['content'])
        debug_info['prompt_user_message'] = str(prompt[1]['content'][:500])
        debug_info['num_attached_images'] = 0
    else:
        prompt = _build_multimodal_prompt(
            combined_text,
            multimodal['audio_transcript'],
            multimodal['frames'],
            parent,
            children
        )
    debug_info['prompt_system_message'] = str(prompt[0]['content'])
    debug_info['prompt_user_message'] = str(prompt[1]['content'][:500])
    debug_info['num_attached_images'] = len(multimodal['frames'])
    if debug and row.name is not None and row.name < 5:
        print(f"[DEBUG] Prompt system message:\n{prompt[0]['content']}\n")
        print(f"[DEBUG] Prompt user message (truncated):\n{prompt[1]['content'][:500]}...\n")
        print(f"[DEBUG] Number of attached images: {len(multimodal['frames'])}")

    # OpenAI API call (GPT-4o, multimodal or text-only)
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model="gpt-5-mini",
            messages=prompt,
            temperature=1,
        )
        result = response.choices[0].message.content
        # Try to extract token usage if available
        token_usage = None
        if hasattr(response, 'usage') and response.usage is not None:
            # OpenAI v1+ returns usage as an object with total_tokens
            token_usage = getattr(response.usage, 'total_tokens', None)
        elif hasattr(response, 'get'):
            # fallback for dict-like
            usage = response.get('usage', None)
            if usage:
                token_usage = usage.get('total_tokens', None)
        debug_info['openai_response'] = str(result)
        debug_info['openai_token_usage'] = token_usage
        # Aggregate debug info for all rows in a single file
        debug_file = "/Users/cheyennehawkings/Documents/video_analysis_debug_report.json"
        try:
            if os.path.exists(debug_file):
                with open(debug_file, "r") as f:
                    all_debugs = json.load(f)
            else:
                all_debugs = {}
        except Exception:
            all_debugs = {}
        all_debugs[str(row.name)] = debug_info
        with open(debug_file, "w") as f:
            json.dump(all_debugs, f, indent=2)
        # Print debug info to terminal for first 5 rows only
        if debug and row.name is not None and row.name < 5:
            print(f"[DEBUG] OpenAI response:\n{result}\n")
        if return_token_usage:
            return result, token_usage
        return result
    except Exception as e:
        logging.error(f"OpenAI multimodal call failed: {e}")
        debug_info['openai_error'] = str(e)
        # Aggregate debug info for all rows in a single file
        debug_file = "/Users/cheyennehawkings/Documents/video_analysis_debug_report.json"
        try:
            if os.path.exists(debug_file):
                with open(debug_file, "r") as f:
                    all_debugs = json.load(f)
            else:
                all_debugs = {}
        except Exception:
            all_debugs = {}
        all_debugs[str(row.name)] = debug_info
        with open(debug_file, "w") as f:
            json.dump(all_debugs, f, indent=2)
        # Print debug info to terminal for first 5 rows only
        if debug and row.name is not None and row.name < 5:
            print(f"[DEBUG] OpenAI call error: {e}")
        if return_token_usage:
            return None, None
        return None

# Example usage in a loop:
# for idx, row in df.iterrows():
#     parent = ... # your parent category logic
#     children = ... # your child category list
#     result = classify_ad_multimodal(row, parent, children, debug=True)