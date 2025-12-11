"""Ad classification gating + optional video enrichment prototype.

Workflow Overview:
1. Load a slice of ad sample data (random 200 rows -> longest 5 by duration).
2. For each ad attempt FAST child category mapping using the *hardcoded* Zappi taxonomy.
3. Build a baseline textual prompt (metadata only) and score token overlap across child categories.
4. Decide whether to ESCALATE to video enrichment (objects + captions + subtitles) using gating heuristics:
    - ambiguous advertiser second category tokens (generic / broad) OR
    - low baseline overlap score OR
    - narrow margin between top baseline candidates OR
    - no baseline overlap at all.
5. If escalated: lazy-load video analyzer, extract enrichment, recompute overlap and possibly change prediction.
6. Record A/B comparison columns:
    - child_cat_baseline (baseline token overlap result)
    - child_cat_enriched (post-enrichment token overlap result)
    - final_child_category (resolution priority: fast deterministic > enriched > baseline)
7. Emit summary statistics of fast vs baseline vs enriched usage and change rates.

Important: The taxonomy is intentionally hardcoded (stable) and is the single allowed label space.
No external LLM call is made in this prototype—classification is heuristic + enrichment constrained to that list.

CLI Flags:
    --sample-size N              Limit number of rows loaded (default 200)
    --max-enrich N               Cap number of ads allowed to escalate to enrichment (default unlimited)
    --min-enrich N               Force at least this many enrichments (overrides gating until reached)
    --skip-video                 Disable video enrichment (forces fast/baseline only)
    --skip-classification        Exit after sampling (debug dry-run)
    --apply-approvals FILE       Apply previously human-approved child categories (JSON: {"ad_id": "child_category", ...})
    --emit-pending-approvals     Write pending_approvals_<ts>.json for ads not resolved by fast path
    --output-prefix PREFIX       Prefix for output artifacts (results, debug, metrics)
    --random-seed SEED           Deterministic random sampling (switches from head() to sample())

Approval Workflow Stub:
    If --emit-pending-approvals is set, we output pending_approvals_<timestamp>.json containing entries for ads where classification_path != 'fast'.
    Human reviewers add an 'approved_child_category' field; the modified file can be fed back with --apply-approvals.
    Applied approvals override final_child_category and classification_path is marked 'approved'.

Graceful Fallback:
    Future integration of an LLM classifier should catch exceptions (missing key, timeout) and downgrade to current heuristic logic.

Example Approvals File (JSON dict):
{
    "12345": "Snacks - Chips",
    "67890": "Beverages - Soft Drinks"
}

Example Pending Approvals Entry (array element):
{
    "ad_id": "12345",
    "advertiser_second_category": "Food & Snacks",
    "baseline_child_cat": "Snacks - General",
    "enriched_child_cat": "Snacks - Chips",
    "suggested_child_category": "Snacks - Chips",
    "classification_path": "enriched",
    "enrichment_reason": "narrow_margin;low_baseline_score"
}

Metrics JSON fields (selected):
    fast_count / processed -> percent_fast
    enriched_count / processed -> percent_enriched
    changed_count / max(1,enriched_count) -> percent_changed_among_enriched
    enrichment_used_count / processed -> enrichment_utilization
    escalate_attempts_used == max_enrich_cap (when cap set) -> cap_hit
"""
# Assuming you add this import to the top of your script for the helper function
# from video_analyzer import get_video_duration # <-- You might need to add this
import logging
import os
import sys
import pandas as pd
import cv2
from video_analyzer import VideoAnalyzer, AnalysisConfig, VideoAnalysisResult
import json
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional
import argparse
import uuid
from pathlib import Path
import math
try:
    import numpy as _np  # optional; used for type checking in sanitizer
except Exception:  # graceful if numpy not installed
    _np = None
from zappi_child_cat_adclarity_mapper import (
    classify_ads_parent_openai,
    classify_ads_child_openai,
    PARENT_PROMPT_COLUMNS,
    CHILD_PROMPT_COLUMNS,
    _build_parent_prompt,
    _build_child_prompt,
    _combine_row_text,
)

# Classification / mapping helpers
from category_mapping_helpers import (
    fast_map_adclarity_category,
    heuristic_classify,  # kept for potential future expansion
    load_alias_map,
    flatten_zappi_children,
    summarize_objects,
    summarize_captions,
    compute_confidence,
    normalize,
)
from zappi_child_cat_adclarity_mapper import ZAPPI_CHILD_CATEGORIES_BY_PARENT  # Hardcoded stable taxonomy

# Derive a reverse lookup (parent by child) if needed later for reporting
PARENT_BY_CHILD = {child: parent for parent, children in ZAPPI_CHILD_CATEGORIES_BY_PARENT.items() for child in children}
# Add parent directory to Python path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
# (Optional) Remove unused heavy imports; only using VideoAnalyzer from local module
# Set up logging
logging.basicConfig(level=logging.INFO,
                     format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

def build_prompt_enrichment(result: VideoAnalysisResult, max_objects: int = 20, max_caption_chars: int = 1000, max_subtitle_chars: int = 1000) -> str:
    """Build a compact enrichment string from objects + captions or subtitles.
    Priority: real captions -> pseudo captions -> subtitles -> none.
    Format: "Objects: obj1, obj2 ... | Captions: cap1 || cap2" or fallback to subtitle lines.
    """
    try:
        # Unique object names preserving order of appearance
        seen = set()
        unique_objects = []
        for obj in result.detected_objects:
            name = (obj.get('name') or obj.get('object') or '').strip()
            if name and name not in seen:
                seen.add(name)
                unique_objects.append(name)
            if len(unique_objects) >= max_objects:
                break
        objects_part = ', '.join(unique_objects)

        # Real captions only (exclude pseudo marker)
        real_caps = [c.get('text','').strip() for c in result.scene_captions if c.get('text') and not c.get('pseudo')]
        captions = real_caps
        if not captions:  # fallback to any caption (including pseudo)
            captions = [c.get('text','').strip() for c in result.scene_captions if c.get('text')]
        # If still empty, try subtitles
        subtitle_lines = []
        if hasattr(result, 'subtitle_lines') and result.subtitle_lines:
            sub_seen = set()
            for s in result.subtitle_lines:
                t = s.get('text','').strip()
                if not t:
                    continue
                low = t.lower()
                if low in sub_seen:
                    continue
                sub_seen.add(low)
                subtitle_lines.append(t)
                if len(subtitle_lines) >= 6:
                    break
        # Deduplicate captions
        dedup_caps = []
        cap_seen = set()
        for c in captions:
            if not c:
                continue
            if c not in cap_seen:
                cap_seen.add(c)
                dedup_caps.append(c)
        caption_str = ' || '.join(dedup_caps)
        if not caption_str and subtitle_lines:
            caption_str = ' / '.join(subtitle_lines)
        # Truncation (shared budget)
        if len(caption_str) > max_caption_chars:
            caption_str = caption_str[:max_caption_chars].rsplit(' ',1)[0] + '…'
        parts = []
        if objects_part:
            parts.append(f"Objects: {objects_part}")
        if caption_str:
            parts.append(f"Captions: {caption_str}")
        return ' | '.join(parts)
    except Exception:
        return ''
def print_analysis_results(video_url: str, result: VideoAnalysisResult):
    print(f"\n--- Analysis Results for {video_url} ---")

    # Detected Objects
    print("\nDetected Objects:")
    for obj in result.detected_objects:
        print(f" - {obj['name']} (Confidence: {obj['score']:.2f})")

    # Scene Captions
    print("\nScene Captions:")
    for caption in result.scene_captions:
        print(f" - {caption['text']} (Confidence: {caption['confidence']:.2f})")

    # Scene Changes
    print(f"\nTotal Scene Changes Detected: {len(result.scene_changes)}")

    # Extracted Text
    print("\nExtracted Text:")
    for text in result.text_content:
        print(f" - {text}")

    # Metrics
    print("\nMetrics:")
    for key, value in result.metrics.items():
        print(f" - {key}: {value}")

    if result.errors:
        print("\nErrors:")
        for err in result.errors:
            print(f" - {err}")

    print("\n----------------------------------------\n")


def get_video_duration(video_url):
    try:
        cap = cv2.VideoCapture(video_url)
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps if fps > 0 else None
        cap.release()
        return duration
    except Exception:
        return None

def parse_args():
    p = argparse.ArgumentParser(description="Ad classification gating + optional video enrichment prototype")
    p.add_argument('--sample-size', type=int, default=200, help='Number of ads to process (default 200)')
    p.add_argument('--max-enrich', type=int, default=None, help='Maximum number of ads allowed to escalate to enrichment')
    p.add_argument('--min-enrich', type=int, default=0, help='Minimum number of ads to enrich (force escalation until met)')
    p.add_argument('--enriched-min-gain', type=int, default=1, help='Minimum additional token overlap score required for enriched prediction to override baseline (default 1). Set 0 to always allow enriched change.')
    p.add_argument('--synthetic-enrichment', action='store_true', help='Generate synthetic enrichment text (no video access) to test gating & gain logic quickly')
    p.add_argument('--skip-video', action='store_true', help='Disable any video enrichment logic (baseline only)')
    p.add_argument('--skip-classification', action='store_true', help='Stop after sampling (dry-run)')
    p.add_argument('--apply-approvals', type=str, help='Path to approvals JSON mapping ad_id -> approved child category')
    p.add_argument('--emit-pending-approvals', action='store_true', help='Emit pending approvals JSON file')
    p.add_argument('--output-prefix', type=str, default='', help='Prefix for output artifact filenames')
    p.add_argument('--random-seed', type=int, help='If set, perform random sampling with provided seed (instead of head)')
    p.add_argument('--input-csv', type=str, default='/Users/cheyennehawkings/Documents/ad_sample_trial.csv', help='Input CSV (default ad_sample_trial.csv)')
    p.add_argument('--integrated-llm', action='store_true', help='After heuristic/enrichment pass, run full LLM classification using injected (real or synthetic) video analysis into child prompts and capture prompts in debug JSON')
    p.add_argument('--integrated-llm-limit', type=int, default=10, help='Max rows to feed into integrated LLM prompt capture (default 10)')
    p.add_argument('--integrated-audio-transcript', action='store_true', help='Attempt audio transcription (if enabled in mapper) for integrated LLM subset and inject transcript into VIDEO_ANALYSIS')
    return p.parse_args()

from typing import Optional as _Opt

def load_approvals(path: _Opt[str]) -> Dict[str,str]:
    if not path:
        return {}
    try:
        with open(path,'r') as f:
            data = json.load(f)
        # Support list of dicts variant
        if isinstance(data, list):
            out = {}
            for item in data:
                if isinstance(item, dict):
                    ad_id = str(item.get('ad_id')) if 'ad_id' in item else None
                    cat = item.get('approved_child_category') or item.get('child_category') or item.get('final_child_category')
                    if ad_id and cat:
                        out[ad_id] = str(cat)
            return out
        elif isinstance(data, dict):
            return {str(k): str(v) for k,v in data.items() if v}
    except Exception as e:
        logger.error(f"Failed to load approvals file {path}: {e}")
    return {}

def write_json(data: Any, path: str):
    try:
        with open(path,'w') as f:
            json.dump(data,f,indent=2)
        logger.info(f"Wrote {path}")
    except Exception as e:
        logger.error(f"Failed to write {path}: {e}")

def inject_llm_classification(rows_df: pd.DataFrame, video_results_map: Dict[int, VideoAnalysisResult], do_audio: bool = False) -> pd.DataFrame:
    """Run parent + child LLM classification using the mapper but override VIDEO_ANALYSIS per row.
    rows_df must contain the columns needed by the mapper (Brand, Category, Campaign, Campaign text, etc.).
    video_results_map: mapping of original dataframe index -> VideoAnalysisResult object.
    """
    # Copy to avoid mutating caller dataframe
    work = rows_df.copy(deep=True)
    # Build VIDEO_ANALYSIS dicts in the exact structure expected by _format_video_analysis
    video_dicts = {}
    # Lazy import of audio transcriber helper (may not exist in older versions)
    if do_audio:
        try:
            from zappi_child_cat_adclarity_mapper import _transcribe_audio_from_url as _tx_helper
        except Exception:
            _tx_helper = None
    for ridx, vres in video_results_map.items():
        try:
            vd = {
                'detected_objects': [
                    {'object': (o.get('name') or o.get('object') or '').strip(), 'confidence': o.get('score') or o.get('confidence', 0.0)}
                    for o in vres.detected_objects if (o.get('name') or o.get('object'))
                ],
                'scene_captions': [
                    {'text': (c.get('text') or '').strip(), 'confidence': c.get('confidence', 0.0)}
                    for c in vres.scene_captions if c.get('text')
                ],
                'scene_changes': [
                    {
                        'start_time': sc.get('start_time'),
                        'end_time': sc.get('end_time'),
                        'duration': (sc.get('end_time') - sc.get('start_time')) if (sc.get('end_time') and sc.get('start_time')) else None,
                        'confidence': sc.get('confidence', 0.8)
                    }
                    for sc in vres.scene_changes
                ],
                'text_content': list(set([t for t in vres.text_content if isinstance(t, str) and t.strip()])) if hasattr(vres, 'text_content') else []
            }
            # Optionally attach audio transcript if helper present and we can find a video_url in original row
            if do_audio and '_tx_helper' in locals() and _tx_helper:
                try:
                    # Use the original dataframe row to fetch video url if present
                    original_row = rows_df.loc[ridx] if ridx in rows_df.index else None
                    vurl = None
                    if original_row is not None:
                        for c in original_row.index:
                            val = original_row.get(c)
                            if isinstance(val, str) and val.startswith('http') and any(ext in val.lower() for ext in ['.mp4','.mov','.m4v','.avi','.wmv','.mkv','/creatives/']):
                                vurl = val
                                break
                    if vurl:
                        tx = _tx_helper(vurl)
                        if tx:
                            vd['audio_transcript'] = tx
                except Exception:
                    pass
            video_dicts[ridx] = vd
        except Exception:
            video_dicts[ridx] = {}
    # Attach placeholder column recognized by mapper
    work['VIDEO_ANALYSIS'] = pd.NA
    for ridx, vd in video_dicts.items():
        if ridx in work.index:
            work.at[ridx, 'VIDEO_ANALYSIS'] = vd
    # Run parent classification WITHOUT triggering new video analysis (set analyze_video False)
    parented = classify_ads_parent_openai(work, analyze_video=False)
    # Ensure our injected analysis isn't overwritten (parent step sets VIDEO_ANALYSIS again to NA)
    for ridx, vd in video_dicts.items():
        if ridx in parented.index:
            parented.at[ridx, 'VIDEO_ANALYSIS'] = vd
    # Run child classification (will pull video data into prompt)
    final = classify_ads_child_openai(parented)
    return final

def main():
    args = parse_args()
    logger.info(f"Reading ad sample data from {args.input_csv} ...")
    df = pd.read_csv(args.input_csv)

    # Rename columns if needed
    if 'URL' in df.columns:
        logger.info("Renaming 'URL' to 'video_url' and 'URL count' to 'ad_id'...")
        df = df.rename(columns={'URL': 'video_url'})
    if 'URL count' in df.columns:
        df = df.rename(columns={'URL count': 'ad_id'})

    # Faster path: take a smaller head sample and skip duration probing (will only open video if enrichment needed)
    SAMPLE_SIZE = args.sample_size
    if args.random_seed is not None:
        logger.info(f"Random sampling {SAMPLE_SIZE} rows with seed {args.random_seed}")
        sample_df = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=args.random_seed).copy()
    else:
        sample_df = df.head(SAMPLE_SIZE).copy()
    debug_rows = []
    # Create simple debug entries without duration pre-scan
    for i, row in sample_df.iterrows():
        debug_rows.append({
            'ad_index': i,
            'ad_id': row.get('ad_id'),
            'video_url': row.get('video_url'),
            'duration_sec': None,
            'fps': None,
            'frame_count': None,
            'open_ok': None,
            'duration_error': 'skipped_duration_scan',
            'analysis_status': 'pending',
            'baseline_prompt': None,
            'enriched_prompt': None,
            'baseline_top_candidates': None,
            'enriched_top_candidates': None,
            'baseline_top_score': None,
            'enriched_top_score': None
            ,'synthetic_enrichment': False
        })
    longest_ads = sample_df  # re-use variable for downstream loop
    logger.info(f"Proceeding with gated classification for {len(longest_ads)} sampled ads (duration scan skipped)...")
    if args.skip_classification:
        logger.info("--skip-classification specified; exiting after sampling stage.")
        return

    # Gating + classification setup ---------------------------------
    alias_file = None
    try:
        cand = [f for f in os.listdir('.') if f.startswith('adclarity_aliases_') and f.endswith('.json')]
        if cand:
            alias_file = sorted(cand)[-1]
    except Exception:
        alias_file = None
    alias_map = load_alias_map(alias_file) if alias_file else {}
    all_child_categories: List[str] = flatten_zappi_children(ZAPPI_CHILD_CATEGORIES_BY_PARENT)

    AMBIGUOUS_TERMS = {'other','misc','general','brand','branding','services','solutions','online','online services'}
    MIN_BASELINE_SCORE = 2    # token overlap acceptance threshold
    MIN_BASELINE_MARGIN = 1   # difference between top1 and top2 scores to avoid escalation

    analyzer: _Opt[VideoAnalyzer] = None  # lazy init when escalation required
    escalate_count = 0
    forced_enrich_count = 0

    # Validate min/max interplay
    if args.min_enrich and args.max_enrich is not None and args.min_enrich > args.max_enrich:
        logger.warning(f"--min-enrich {args.min_enrich} > --max-enrich {args.max_enrich}; adjusting max to min")
        args.max_enrich = args.min_enrich

    def get_analyzer() -> VideoAnalyzer:
        nonlocal analyzer
        if analyzer is None:
            logger.info("Lazy-initializing video analyzer for enrichment phase...")
            # Expanded limits for up to ~90s creatives. Defaults can be overridden via env vars:
            #   ZAPPI_VIDEO_MAX_FRAMES (int)                -> total frame cap (default 120)
            #   ZAPPI_VIDEO_CAPTION_MAX_FRAMES (int)        -> number of frames to caption (default 6)
            #   ZAPPI_VIDEO_CAPTION_TIME_BUDGET (float)     -> seconds budget for caption phase (default 40.0)
            #   ZAPPI_VIDEO_SUBTITLE_MAX_FRAMES (int)       -> frames to attempt OCR for subtitles (default 30)
            # Rationale:
            #   90s @ 1fps => 90 frames; allow 120 for headroom. More caption frames & time budget improve richness.
            max_frames = int(os.getenv('ZAPPI_VIDEO_MAX_FRAMES', '1000'))
            caption_max_frames = int(os.getenv('ZAPPI_VIDEO_CAPTION_MAX_FRAMES', '120'))
            caption_time_budget = float(os.getenv('ZAPPI_VIDEO_CAPTION_TIME_BUDGET', '120.0'))
            subtitle_max_frames = int(os.getenv('ZAPPI_VIDEO_SUBTITLE_MAX_FRAMES', '200'))
            analyzer = VideoAnalyzer(
                AnalysisConfig(
                    detection_threshold=0.5,
                    caption_threshold=0.5,
                    scene_threshold=0.3,
                    fps=1,  # Keep low fps for broad coverage over longer ads
                    max_workers=3,
                    enable_caption=True,
                    enable_owl=False,
                    enable_detr=True,
                    enable_ocr=False,
                    max_frames=max_frames,
                    target_max_dim=512,
                    early_object_threshold=12,   # Slightly higher to avoid premature early exit on longer ads
                    early_min_frames=8,
                    caption_max_frames=caption_max_frames,
                    caption_strategy='uniform' if caption_max_frames > 3 else 'first_mid_last',
                    caption_time_budget=caption_time_budget,
                    enable_subtitles=True,
                    subtitle_max_frames=subtitle_max_frames
                )
            )
        return analyzer

    def tokenize_local(text: str) -> List[str]:  # lightweight internal reuse
        return normalize(text).split()

    def overlap_scores(prompt: str, categories: List[str]) -> List[Tuple[str,int]]:
        if not prompt:
            return []
        ptoks = set(tokenize_local(prompt))
        out: List[Tuple[str,int]] = []
        for c in categories:
            ctoks = set(tokenize_local(c))
            score = len(ptoks & ctoks)
            if score > 0:
                out.append((c, score))
        out.sort(key=lambda x: x[1], reverse=True)
        return out

    def build_baseline_prompt(row: pd.Series) -> str:
        """Build the baseline metadata-only prompt.

        Requirements (user request): must always surface brand (advertiser name),
        advertiser second category, and campaign name, plus campaign text when present.

        We now support BOTH the new canonical columns (Brand, Category, Campaign, Campaign text)
        and the legacy AdClarity columns (ADVERTISER_NAME, ADVERTISER_SECOND_CATEGORY, CAMPAIGN_NAME,
        SOCIAL_CAMPAIGN_TEXT). For each logical field we:
          1. Prefer the new canonical column value if non-empty.
          2. Fallback to the legacy column if present/non-empty.
          3. Emit a '(missing)' placeholder if neither has content so the prompt is auditable.

        We deliberately standardize the label names to the LEGACY field names (except Campaign text)
        to keep continuity with previously logged prompts / downstream regex expectations.
        """
        field_specs = [
            ('ADVERTISER_NAME', ['Brand', 'ADVERTISER_NAME']),
            ('ADVERTISER_SECOND_CATEGORY', ['Category', 'ADVERTISER_SECOND_CATEGORY']),
            ('CAMPAIGN_NAME', ['Campaign', 'CAMPAIGN_NAME']),
            ('Campaign text', ['Campaign text', 'SOCIAL_CAMPAIGN_TEXT']),
        ]
        parts: List[str] = []
        for label, candidates in field_specs:
            chosen_val = None
            for cand in candidates:
                if cand in row and pd.notna(row[cand]):
                    sval = str(row[cand]).strip()
                    if sval:
                        chosen_val = sval
                        break
            if chosen_val is None:
                parts.append(f"{label}: (missing)")
            else:
                parts.append(f"{label}: {chosen_val}")
        return ' | '.join(parts)

    def build_enriched_prompt(base: str, enrichment: str) -> str:
        return base + (' || Video Enrichment: ' + enrichment if enrichment else '')

    STOPWORDS_SYN = { 'the','and','or','of','to','a','in','for','with','at','on','by','from','an','is','are','be','this','that','as','it','your','you','our','we' }
    def build_synthetic_enrichment(baseline: str, max_objects: int = 4, max_caption_tokens: int = 6) -> str:
        toks = [t for t in tokenize_local(baseline) if t not in STOPWORDS_SYN]
        seen = set()
        uniq = []
        for t in toks:
            if t not in seen:
                seen.add(t)
                uniq.append(t)
            if len(uniq) >= (max_objects + max_caption_tokens + 4):  # small upper bound
                break
        obj_tokens = uniq[:max_objects]
        cap_tokens = uniq[max_objects:max_objects+max_caption_tokens]
        objects_part = ', '.join(obj_tokens) if obj_tokens else ''
        caption_part = ' || '.join(cap_tokens) if cap_tokens else ''
        parts = []
        if objects_part:
            parts.append(f"Objects: {objects_part}")
        if caption_part:
            parts.append(f"Captions: {caption_part}")
        if not parts:
            parts.append('Objects: synthetic')
        return ' | '.join(parts)

    def should_escalate(second_cat: str, baseline_sc: List[Tuple[str,int]], fast_deterministic: bool) -> Tuple[bool, List[str]]:
        reasons = []
        if fast_deterministic:
            return False, reasons
        norm_second = normalize(second_cat or '')
        tokens = set(norm_second.split())
        if tokens & AMBIGUOUS_TERMS:
            reasons.append('ambiguous_second_cat')
        if not baseline_sc:
            reasons.append('no_baseline_overlap')
        else:
            top1 = baseline_sc[0][1]
            top2 = baseline_sc[1][1] if len(baseline_sc) > 1 else 0
            if top1 < MIN_BASELINE_SCORE:
                reasons.append('low_baseline_score')
            if (top1 - top2) <= MIN_BASELINE_MARGIN and top2 > 0:
                reasons.append('narrow_margin')
        return (len(reasons) > 0), reasons

    # Create results dataframe
    results_df = pd.DataFrame()

    # Process each ad through gating & optional enrichment
    for idx, ad in longest_ads.iterrows():
        logger.info(f"\nProcessing ad {ad.get('ad_id', idx)}")
        print(f"\nProcessing ad {ad.get('ad_id', idx)}:")
        # Duration intentionally omitted (skipped pre-scan)
        print(f"URL: {ad['video_url']}")

        # Update debug entry reference (match by original index if present)
        dbg_match = next((d for d in debug_rows if d['video_url'] == ad['video_url']), None)
        if dbg_match:
            dbg_match['analysis_status'] = 'started'

        try:
            # FAST MAPPING
            raw_second = ad.get('ADVERTISER_SECOND_CATEGORY')
            if raw_second is None or (isinstance(raw_second, float) and pd.isna(raw_second)):
                advertiser_second = ''
            else:
                advertiser_second = str(raw_second)
            try:
                fast_res = fast_map_adclarity_category(advertiser_second, ZAPPI_CHILD_CATEGORIES_BY_PARENT, alias_map=alias_map)
            except Exception as fe:
                logger.error(f"Fast mapping failure for ad {ad.get('ad_id', idx)}: {fe}")
                # Graceful fallback: treat as no fast match
                class Dummy:
                    matched=None; candidates=[]; reason='fast_exception'; deterministic=False
                fast_res = Dummy()

            baseline_prompt = build_baseline_prompt(ad)
            # Always show baseline prompt for transparency
            print("\n--- BASELINE PROMPT (ad {}) ---".format(ad.get('ad_id', idx)))
            print(baseline_prompt if baseline_prompt else '(empty)')
            print("--- END BASELINE PROMPT ---")
            if dbg_match is not None:
                dbg_match['baseline_prompt'] = baseline_prompt
            try:
                baseline_scores = overlap_scores(baseline_prompt, all_child_categories)
            except Exception as be:
                logger.error(f"Baseline scoring failure for ad {ad.get('ad_id', idx)}: {be}")
                baseline_scores = []
            baseline_pred = baseline_scores[0][0] if baseline_scores else None
            baseline_top_score = baseline_scores[0][1] if baseline_scores else 0
            if dbg_match is not None:
                dbg_match['baseline_top_candidates'] = baseline_scores[:5]
                dbg_match['baseline_top_score'] = baseline_top_score

            escalate, reasons = should_escalate(advertiser_second, baseline_scores, fast_res.deterministic and bool(fast_res.matched))
            classification_path = 'fast' if (fast_res.matched and fast_res.deterministic) else 'baseline'
            enrichment_used = False
            result_obj = None
            enrichment_str = ''
            enriched_pred = None

            # Force enrichment to satisfy minimum quota (only if not fast deterministic and video allowed)
            if (not escalate and args.min_enrich and escalate_count < args.min_enrich and not args.skip_video and not (fast_res.matched and fast_res.deterministic)):
                escalate = True
                reasons.append('forced_min_enrich')
                forced_enrich_count += 1

            if escalate:
                if args.max_enrich is not None and escalate_count >= args.max_enrich:
                    reasons.append('max_enrich_cap_reached')
                    escalate = False
                if args.skip_video:
                    reasons.append('video_disabled')
                    escalate = False

            enrichment_attempted = False
            if escalate:
                classification_path = 'enrichment_pending'
                enrichment_attempted = True
                # Count escalation immediately (previously only when gain applied)
                escalate_count += 1
                if args.synthetic_enrichment:
                    try:
                        enrichment_str = build_synthetic_enrichment(baseline_prompt)
                        enriched_prompt = build_enriched_prompt(baseline_prompt, enrichment_str)
                        print("\n=== ENRICHED PROMPT (synthetic ad {}) ===".format(ad.get('ad_id', idx)))
                        print(enriched_prompt if enriched_prompt else '(empty)')
                        print("=== END ENRICHED PROMPT ===")
                        if dbg_match is not None:
                            dbg_match['enriched_prompt'] = enriched_prompt
                            dbg_match['synthetic_enrichment'] = True
                        enriched_scores = overlap_scores(enriched_prompt, all_child_categories)
                        enriched_pred = enriched_scores[0][0] if enriched_scores else None
                        enriched_top_score = enriched_scores[0][1] if enriched_scores else 0
                        if dbg_match is not None:
                            dbg_match['enriched_top_candidates'] = enriched_scores[:5]
                            dbg_match['enriched_top_score'] = enriched_top_score
                        gain_required = args.enriched_min_gain if args.enriched_min_gain is not None else 0
                        gain = (enriched_top_score - baseline_top_score)
                        # Always mark enriched once escalated (user wants full enrichment coverage)
                        classification_path = 'enriched'
                        enrichment_used = bool(enriched_pred and (not baseline_pred or gain >= gain_required))
                    except Exception as se:
                        logger.error(f"Synthetic enrichment failure for ad {ad.get('ad_id', idx)}: {se}")
                        reasons.append('synthetic_enrichment_exception')
                        classification_path = 'baseline_fallback'
                else:
                    # Attempt real video enrichment
                    cap_test = cv2.VideoCapture(ad['video_url'])
                    if not cap_test.isOpened():
                        if dbg_match:
                            dbg_match['analysis_status'] = 'skip_open_failed'
                        reasons.append('video_open_failed')
                    else:
                        cap_test.release()
                        try:
                            va = get_analyzer()
                            bucket = ''
                            key = ad['video_url']
                            result_obj = va.analyze_video(bucket, key)
                            enrichment_str = build_prompt_enrichment(result_obj)
                            enriched_prompt = build_enriched_prompt(baseline_prompt, enrichment_str)
                            # Show enriched prompt (baseline + enrichment) before scoring
                            print("\n=== ENRICHED PROMPT (ad {}) ===".format(ad.get('ad_id', idx)))
                            print(enriched_prompt if enriched_prompt else '(empty)')
                            print("=== END ENRICHED PROMPT ===")
                            if dbg_match is not None:
                                dbg_match['enriched_prompt'] = enriched_prompt
                            enriched_scores = overlap_scores(enriched_prompt, all_child_categories)
                            enriched_pred = enriched_scores[0][0] if enriched_scores else None
                            enriched_top_score = enriched_scores[0][1] if enriched_scores else 0
                            if dbg_match is not None:
                                dbg_match['enriched_top_candidates'] = enriched_scores[:5]
                                dbg_match['enriched_top_score'] = enriched_top_score
                            # Decide if enriched should override baseline based on gain threshold
                            gain_required = args.enriched_min_gain if args.enriched_min_gain is not None else 0
                            gain = (enriched_top_score - baseline_top_score)
                            classification_path = 'enriched'
                            enrichment_used = bool(enriched_pred and (not baseline_pred or gain >= gain_required))
                        except Exception as ee:
                            logger.error(f"Enrichment failure for ad {ad.get('ad_id', idx)}: {ee}")
                            reasons.append('enrichment_exception')
                            classification_path = 'baseline_fallback'
            else:
                reasons.append('sufficient_baseline') if classification_path == 'baseline' else None

            if fast_res.matched and fast_res.deterministic:
                final_child = fast_res.matched
            elif enriched_pred:
                final_child = enriched_pred
            else:
                final_child = baseline_pred or fast_res.matched

            changed = bool(enriched_pred and baseline_pred and enriched_pred != baseline_pred)
            confidence = compute_confidence(classification_path, fast_res.deterministic, changed)

            ad_data = ad.to_dict()
            if result_obj:
                ad_data.update({
                    'detected_objects': [o['name'] for o in result_obj.detected_objects],
                    'scene_captions': [c['text'] for c in result_obj.scene_captions],
                    'scene_count': len(result_obj.scene_changes),
                    'extracted_text': result_obj.text_content,
                    'subtitle_lines': [s['text'] for s in getattr(result_obj, 'subtitle_lines', [])],
                    'subtitle_line_count': len(getattr(result_obj, 'subtitle_lines', [])),
                    'avg_detection_confidence': result_obj.metrics.get('avg_detection_confidence'),
                    'analysis_duration': result_obj.metrics.get('total_duration'),
                    'caption_budget_hit': result_obj.metrics.get('caption_budget_hit'),
                    'caption_frames_attempted': result_obj.metrics.get('caption_frames_attempted'),
                    'caption_elapsed_seconds': result_obj.metrics.get('caption_elapsed_seconds')
                })
            else:
                ad_data.update({
                    'detected_objects': [],
                    'scene_captions': [],
                    'scene_count': 0,
                    'extracted_text': [],
                    'subtitle_lines': [],
                    'subtitle_line_count': 0,
                    'avg_detection_confidence': None,
                    'analysis_duration': None,
                    'caption_budget_hit': None,
                    'caption_frames_attempted': None,
                    'caption_elapsed_seconds': None
                })

            ad_data.update({
                'prompt_enrichment': enrichment_str,
                'classification_path': classification_path,
                'enrichment_attempted': enrichment_attempted,
                'fast_child_cat': fast_res.matched,
                'fast_map_reason': fast_res.reason,
                'fast_deterministic': fast_res.deterministic,
                'fast_candidates': ';'.join(fast_res.candidates) if fast_res.candidates else '',
                'baseline_child_cat': baseline_pred,
                'baseline_top_score': baseline_top_score,
                'child_cat_baseline': baseline_pred,          # A/B alias
                'enriched_child_cat': enriched_pred,
                'enriched_top_score': dbg_match.get('enriched_top_score') if dbg_match else None,
                'enriched_gain': (dbg_match.get('enriched_top_score') - baseline_top_score) if (dbg_match and dbg_match.get('enriched_top_score') is not None) else None,
                'child_cat_enriched': enriched_pred,          # A/B alias
                'final_child_category': final_child,
                'enrichment_used': enrichment_used,
                'synthetic_enrichment': bool(args.synthetic_enrichment),
                'enrichment_reason': ';'.join(reasons),
                'classification_confidence': confidence,
                'classification_changed': bool(enriched_pred and baseline_pred and enriched_pred != baseline_pred)
            })

            results_df = pd.concat([results_df, pd.DataFrame([ad_data])], ignore_index=True)

            if dbg_match:
                if result_obj:
                    dbg_match['analysis_status'] = 'success' if not result_obj.errors else 'partial_success'
                    dbg_match['object_count'] = len(result_obj.detected_objects)
                    names = []
                    for o in result_obj.detected_objects:
                        n = o.get('name') or o.get('object')
                        if n and n not in names:
                            names.append(n)
                    dbg_match['top_objects'] = names[:10]
                    dbg_match['scene_captions'] = [c['text'] for c in result_obj.scene_captions]
                    dbg_match['scene_changes_count'] = len(result_obj.scene_changes)
                    dbg_match['prompt_enrichment'] = enrichment_str
                    dbg_match['enrichment_attempted'] = enrichment_attempted
                    dbg_match['subtitle_line_count'] = len(getattr(result_obj, 'subtitle_lines', []))
                    dbg_match['subtitle_sample'] = [s['text'] for s in getattr(result_obj, 'subtitle_lines', [])[:5]]
                else:
                    dbg_match['analysis_status'] = 'fast_or_baseline'
                    dbg_match['prompt_enrichment'] = ''
                    dbg_match['object_count'] = 0
                    dbg_match['top_objects'] = []
                    dbg_match['scene_captions'] = []
                    dbg_match['scene_changes_count'] = 0

        except Exception as e:
            logger.error(f"Error analyzing ad {ad.get('ad_id', idx)}: {str(e)}")
            if dbg_match:
                dbg_match['analysis_status'] = f"error: {e.__class__.__name__}"
            continue

    # Apply approvals (override) if provided
    approvals_map = load_approvals(args.apply_approvals)
    if approvals_map:
        over_ct = 0
        if 'ad_id' in results_df.columns:
            for idx in range(len(results_df)):
                ad_id_val = str(results_df.at[idx,'ad_id']) if not pd.isna(results_df.at[idx,'ad_id']) else None
                if ad_id_val and ad_id_val in approvals_map:
                    results_df.at[idx,'final_child_category'] = approvals_map[ad_id_val]
                    results_df.at[idx,'classification_path'] = 'approved'
                    over_ct += 1
        logger.info(f"Applied {over_ct} approvals overrides from {args.apply_approvals}")

    # Pending approvals emission
    if args.emit_pending_approvals:
        ts = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
        pending_records = []
        for _, row in results_df.iterrows():
            path = row.get('classification_path')
            if path in ('fast','approved'):
                continue
            pending_records.append({
                'ad_id': row.get('ad_id'),
                'advertiser_second_category': row.get('ADVERTISER_SECOND_CATEGORY'),
                'baseline_child_cat': row.get('baseline_child_cat'),
                'enriched_child_cat': row.get('enriched_child_cat'),
                'final_child_category': row.get('final_child_category'),
                'suggested_child_category': row.get('final_child_category'),
                'classification_path': path,
                'enrichment_reason': row.get('enrichment_reason'),
            })
        pending_path = f"{args.output_prefix}pending_approvals_{ts}.json"
        write_json(pending_records, pending_path)

    # Save detailed results
    logger.info("Saving analysis results...")
    results_out = f"{args.output_prefix}video_analysis_sample_results.csv"
    results_df.to_csv(results_out, index=False)

    # Print summary statistics (handle empty results)
    print("\nANALYSIS SUMMARY")
    print("="*40)
    print(f"Total ads processed: {len(results_df)}")
    if results_df.empty:
        print("No ads were processed.")
    else:
        path_counts = results_df['classification_path'].value_counts() if 'classification_path' in results_df.columns else {}
        if len(path_counts):
            print("\nClassification path counts:")
            print(path_counts)
        fast_ct = (results_df['classification_path'] == 'fast').sum() if 'classification_path' in results_df.columns else 0
        enriched_ct = (results_df['classification_path'] == 'enriched').sum() if 'classification_path' in results_df.columns else 0
        baseline_only_ct = ((results_df['classification_path'] == 'baseline') | (results_df['classification_path'] == 'baseline_no_gain')).sum() if 'classification_path' in results_df.columns else 0
        changed_ct = results_df['classification_changed'].sum() if 'classification_changed' in results_df.columns else 0
        print(f"Fast path deterministic assignments: {fast_ct}")
        print(f"Baseline only assignments (no enrichment needed or no gain): {baseline_only_ct}")
        print(f"Enriched assignments (video used): {enriched_ct}")
        print(f"Baseline -> Enriched category changes: {changed_ct}")
        if 'enrichment_used' in results_df.columns:
            print(f"Enrichment escalations: {int(results_df['enrichment_used'].sum())}")
        if 'final_child_category' in results_df.columns:
            print(f"Final child categories assigned: {results_df['final_child_category'].notna().sum()}")
        if enriched_ct > 0 and 'detected_objects' in results_df.columns:
            avg_objs = results_df[results_df['classification_path']=='enriched']['detected_objects'].apply(len).mean()
            print(f"Average objects per enriched ad: {avg_objs:.1f}")

    # Optional integrated LLM classification (parent + child) with prompt capture
    llm_prompt_logs = []
    if getattr(args, 'integrated_llm', False):
        try:
            # Prepare subset (limit) for integrated pass; reuse existing results_df rows
            subset_limit = min(args.integrated_llm_limit, len(results_df))
            subset_df = results_df.head(subset_limit).copy()
            if subset_df.empty:
                logger.warning('Integrated LLM requested but no rows available.')
            else:
                # Fabricate simple video analysis objects from enrichment columns OR synthetic enrichment tokens
                class SimpleVA:
                    def __init__(self, row):
                        det_objs = row.get('detected_objects') or []
                        if isinstance(det_objs, str):
                            # attempt to parse comma separated
                            det_objs = [o.strip() for o in det_objs.split(',') if o.strip()]
                        self.detected_objects = [{'name': o, 'score': 0.85} for o in det_objs]
                        scaps = row.get('scene_captions') or []
                        self.scene_captions = [{'text': c, 'confidence': 0.80} for c in scaps]
                        sc_count = int(row.get('scene_count', 0) or 0)
                        self.scene_changes = [
                            {'start_time': i, 'end_time': i+1, 'confidence': 0.8} for i in range(sc_count)
                        ]
                        self.text_content = row.get('extracted_text') or []
                video_map = {idx: SimpleVA(row) for idx, row in subset_df.iterrows()}
                integrated_df = inject_llm_classification(subset_df, video_map, do_audio=getattr(args,'integrated_audio_transcript', False))
                # Reconstruct prompts for debug JSON
                for ridx, row in integrated_df.iterrows():
                    try:
                        parent_combined = _combine_row_text(row, PARENT_PROMPT_COLUMNS, include_video=False)
                        parent_msgs = _build_parent_prompt(parent_combined) if parent_combined else []
                        child_combined = _combine_row_text(row, CHILD_PROMPT_COLUMNS, include_video=True)
                        children = ZAPPI_CHILD_CATEGORIES_BY_PARENT.get(row.get('PREDICTED_ZAPPI_PARENT_CATEGORY'), [])
                        child_msgs = _build_child_prompt(child_combined, str(row.get('PREDICTED_ZAPPI_PARENT_CATEGORY')), children or []) if child_combined else []
                        # Attempt to pull full & truncated audio transcript if present in VIDEO_ANALYSIS
                        video_analysis = row.get('VIDEO_ANALYSIS') if 'VIDEO_ANALYSIS' in row else None
                        full_tx = None
                        trunc_tx = None
                        if isinstance(video_analysis, dict):
                            full_tx = video_analysis.get('audio_transcript_full') or video_analysis.get('audio_transcript')
                            trunc_tx = video_analysis.get('audio_transcript_truncated')
                        llm_prompt_logs.append({
                            'row_index': int(ridx),
                            'ad_id': row.get('ad_id'),
                            'parent_combined_text': parent_combined,
                            'child_combined_text': child_combined,
                            'parent_prompt_messages': parent_msgs,
                            'child_prompt_messages': child_msgs,
                            'predicted_parent': row.get('PREDICTED_ZAPPI_PARENT_CATEGORY'),
                            'predicted_child': row.get('PREDICTED_ZAPPI_CHILD_CATEGORY'),
                            'raw_child_output': row.get('RAW_CHILD_MODEL_OUTPUT'),
                            'raw_parent_output': row.get('RAW_PARENT_MODEL_OUTPUT'),
                            'audio_transcript_full': full_tx,
                            'audio_transcript_truncated': trunc_tx
                        })
                    except Exception as pe:
                        logger.debug(f"Prompt reconstruction failed for row {ridx}: {pe}")
                # Save a quick preview to stdout
                preview_cols = [c for c in ['PREDICTED_ZAPPI_PARENT_CATEGORY','PREDICTED_ZAPPI_CHILD_CATEGORY','CHILD_PROMPT_TEXT'] if c in integrated_df.columns]
                print('\n=== INTEGRATED LLM PROMPT PREVIEW (first 5 rows) ===')
                if preview_cols:
                    print(integrated_df[preview_cols].head(5).to_string())
                else:
                    print('No preview columns available.')
        except Exception as e:
            logger.error(f"Integrated LLM classification failed: {e}")

    # Persist debug report (now with optional llm prompts)
    debug_report = {
        'generated_at': datetime.utcnow().isoformat() + 'Z',
        'config': (
            {
                'fps': analyzer.config.fps,
                'enable_owl': analyzer.config.enable_owl,
                'enable_detr': analyzer.config.enable_detr,
                'enable_caption': analyzer.config.enable_caption,
                'enable_subtitles': analyzer.config.enable_subtitles,
                'max_frames': analyzer.config.max_frames,
                'early_object_threshold': analyzer.config.early_object_threshold,
                'caption_max_frames': analyzer.config.caption_max_frames,
                'caption_strategy': analyzer.config.caption_strategy,
                'caption_time_budget': analyzer.config.caption_time_budget,
                'lazy_caption': analyzer.config.lazy_caption,
                'subtitle_max_frames': analyzer.config.subtitle_max_frames,
                'subtitle_bottom_pct': analyzer.config.subtitle_bottom_pct,
            } if analyzer else {'lazy_init': True}
        ),
        'total_candidates': int(len(sample_df)),
        'processed': int(len(results_df)),
        'path_counts': results_df['classification_path'].value_counts().to_dict() if 'classification_path' in results_df.columns and not results_df.empty else {},
        'baseline_changed_count': int(results_df['classification_changed'].sum()) if 'classification_changed' in results_df.columns else 0,
        'enrichment_used_count': int(results_df['enrichment_used'].sum()) if 'enrichment_used' in results_df.columns else 0,
    'enrichment_attempted_count': int(results_df['enrichment_attempted'].sum()) if 'enrichment_attempted' in results_df.columns else 0,
        'avg_objects_per_enriched_ad': (
            float(results_df[results_df['classification_path']=='enriched']['detected_objects'].apply(len).mean())
            if ('classification_path' in results_df.columns and not results_df[results_df['classification_path']=='enriched'].empty)
            else 0.0
        ),
        'debug_rows': debug_rows,
        'llm_prompts': llm_prompt_logs
    }
    debug_out = f"{args.output_prefix}video_analysis_debug_report.json"
    # --- JSON Sanitization to handle pd.NA/NaN/numpy scalars -----------------
    def _json_sanitize(obj: Any):
        """Recursively convert objects (pd.NA, NaN, numpy/pandas scalars, datetimes) to JSON-safe values."""
        # Avoid circular references (not expected here)
        if obj is None:
            return None
        # Pandas NA / NaN detection
        try:
            import pandas as _pd
            if obj is _pd.NA:
                return None
        except Exception:
            pass
        # Numbers & NaN
        if isinstance(obj, float) and math.isnan(obj):
            return None
        # numpy scalar types
        if _np is not None and isinstance(obj, (_np.floating, _np.integer, _np.bool_)):
            return obj.item()
        # datetime / timestamp
        if isinstance(obj, datetime):
            return obj.isoformat() + 'Z'
        # Basic types (str, int, float, bool)
        if isinstance(obj, (str, int, float, bool)):
            return obj
        # List / Tuple
        if isinstance(obj, (list, tuple)):
            return [_json_sanitize(v) for v in obj]
        # Dict
        if isinstance(obj, dict):
            return {str(k): _json_sanitize(v) for k, v in obj.items()}
        # Fallback: convert to string
        return str(obj)

    sanitized_debug_report = _json_sanitize(debug_report)
    with open(debug_out, 'w') as f:
        json.dump(sanitized_debug_report, f, indent=2)
    logger.info(f"Wrote debug report to {debug_out}")

    # Metrics summary export (regression-friendly)
    ts = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    metrics = {
        'generated_at': datetime.utcnow().isoformat() + 'Z',
        'sample_size': int(len(longest_ads)),
        'processed': int(len(results_df)),
        'fast_count': int((results_df['classification_path']=='fast').sum()) if 'classification_path' in results_df.columns else 0,
        'enriched_count': int((results_df['classification_path']=='enriched').sum()) if 'classification_path' in results_df.columns else 0,
        'baseline_only_count': int(((results_df['classification_path']=='baseline') | (results_df['classification_path']=='baseline_no_gain')).sum()) if 'classification_path' in results_df.columns else 0,
        'approved_count': int((results_df['classification_path']=='approved').sum()) if 'classification_path' in results_df.columns else 0,
        'changed_count': int(results_df['classification_changed'].sum()) if 'classification_changed' in results_df.columns else 0,
        'enrichment_used_count': int(results_df['enrichment_used'].sum()) if 'enrichment_used' in results_df.columns else 0,
    'enrichment_attempted_count': int(results_df['enrichment_attempted'].sum()) if 'enrichment_attempted' in results_df.columns else 0,
        'avg_objects_per_enriched_ad': (
            float(results_df[results_df['classification_path']=='enriched']['detected_objects'].apply(len).mean())
            if ('classification_path' in results_df.columns and not results_df[results_df['classification_path']=='enriched'].empty)
            else 0.0
        ),
        'max_enrich_cap': args.max_enrich,
        'escalate_attempts_used': escalate_count,
        'min_enrich_target': args.min_enrich,
        'forced_enrich_count': forced_enrich_count,
        # Derived regression helpers
        'percent_fast': None,
        'percent_enriched': None,
        'percent_changed_among_enriched': None,
        'enrichment_utilization': None,
        'cap_hit': False,
    }
    try:
        processed = metrics['processed'] or 0
        if processed:
            metrics['percent_fast'] = metrics['fast_count']/processed
            metrics['percent_enriched'] = metrics['enriched_count']/processed
            metrics['enrichment_utilization'] = metrics['enrichment_used_count']/processed if processed else 0
        if metrics['enriched_count']:
            metrics['percent_changed_among_enriched'] = metrics['changed_count']/metrics['enriched_count']
        if metrics['max_enrich_cap'] is not None and metrics['escalate_attempts_used'] >= metrics['max_enrich_cap']:
            metrics['cap_hit'] = True
    except Exception as me:
        logger.error(f"Metric derivation error: {me}")
    metrics_out = f"{args.output_prefix}metrics_{ts}.json"
    write_json(metrics, metrics_out)
    
if __name__ == "__main__":
    main()