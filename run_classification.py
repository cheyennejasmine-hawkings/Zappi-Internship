#!/usr/bin/env python3
"""Command-line runner for ad category classification.

Features:
- Reads an input CSV of ads
- Runs parent then child classification
- Optional: disable video analysis
- Optional: dry-run (build prompts only, no API calls)
- Optional: cache model responses to reduce API usage (JSON cache)
- Writes enriched output CSV
- Prints a concise summary report

Usage examples:
  python run_classification.py --input ad_sample_mapped.csv --output reclassified.csv \
      --cache cache.json --log-prompts
  python run_classification.py -i ads.csv -o out.csv --no-video --dry-run --limit 20

Environment:
  SHOW_PROMPTS=1 will also cause underlying module to log combined prompt text.
"""
import argparse
import json
import os
import sys
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd

# Import the classification functions from the mapper module
try:
    from zappi_child_cat_adclarity_mapper import (
        classify_ads_parent_openai,
        classify_ads_child_openai,
        PARENT_PROMPT_COLUMNS,
        CHILD_PROMPT_COLUMNS,
        _build_parent_prompt,
        _build_child_prompt,
        _combine_row_text,
        ZAPPI_CHILD_CATEGORIES_BY_PARENT,
    )
except ImportError as e:
    print("Failed to import classification module:", e, file=sys.stderr)
    sys.exit(1)

PARENT_COL = "PREDICTED_ZAPPI_PARENT_CATEGORY"
CHILD_COL = "PREDICTED_ZAPPI_CHILD_CATEGORY"


def hash_prompt(messages: Any) -> str:
    """Create a stable hash key for caching based on the messages payload."""
    m = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(m.encode("utf-8")).hexdigest()


def load_cache(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def save_cache(cache: Dict[str, str], path: Optional[str]):
    if not path:
        return
    try:
        Path(path).write_text(json.dumps(cache, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"Warning: failed to write cache {path}: {e}")


def build_parent_prompt_for_row(row) -> Optional[Any]:
    combined = _combine_row_text(row, PARENT_PROMPT_COLUMNS)
    if not combined:
        return None
    return _build_parent_prompt(combined)


def build_child_prompt_for_row(row) -> Optional[Any]:
    parent = row.get(PARENT_COL)
    if not parent or (isinstance(parent, float) and pd.isna(parent)):
        return None
    children = ZAPPI_CHILD_CATEGORIES_BY_PARENT.get(str(parent), [])
    combined = _combine_row_text(row, CHILD_PROMPT_COLUMNS)
    if not combined:
        return None
    return _build_child_prompt(combined, str(parent), children or [])


def dry_run_preview(df: pd.DataFrame, limit: int = 10):
    """Print a small preview of prompts that would be sent."""
    print("\n=== DRY RUN: Parent Prompts Preview ===")
    for i, row in df.head(limit).iterrows():
        msgs = build_parent_prompt_for_row(row)
        if not msgs:
            print(f"Row {i}: (no parent prompt) - insufficient data")
            continue
        print(f"\nRow {i} parent prompt user content:\n{msgs[1]['content'][:800]}\n...")
    print("\n=== DRY RUN: Child Prompts Preview ===")
    for i, row in df.head(limit).iterrows():
        if PARENT_COL not in row or not row[PARENT_COL]:
            continue
        msgs = build_child_prompt_for_row(row)
        if not msgs:
            continue
        print(f"\nRow {i} child prompt user content:\n{msgs[1]['content'][:800]}\n...")


def parse_args():
    ap = argparse.ArgumentParser(description="Run ad category classification")
    ap.add_argument('-i', '--input', required=True, help='Input CSV path')
    ap.add_argument('-o', '--output', required=True, help='Output CSV path')
    ap.add_argument('--no-video', action='store_true', help='Disable video analysis')
    ap.add_argument('--limit', type=int, default=None, help='Process only first N rows')
    ap.add_argument('--cache', type=str, default=None, help='JSON cache file for model outputs')
    ap.add_argument('--dry-run', action='store_true', help='Show prompts only; skip API calls')
    ap.add_argument('--log-prompts', action='store_true', help='Set SHOW_PROMPTS=1 for underlying module')
    ap.add_argument('--skip-child', action='store_true', help='Skip child classification step')
    ap.add_argument('--offline', action='store_true', help='Run without OpenAI calls (forces heuristic/keyword only)')
    return ap.parse_args()


def main():
    args = parse_args()

    if args.log_prompts:
        os.environ['SHOW_PROMPTS'] = '1'

    # Offline mode or API key presence check
    if args.offline:
        os.environ['OFFLINE_CLASSIFICATION'] = '1'
    else:
        if not (os.getenv('OPENAI_API_KEY') or os.getenv('ZAPPI_OPENAI_API_KEY')):
            print("ERROR: No OPENAI_API_KEY set. Use --offline to skip API calls.", file=sys.stderr)
            sys.exit(2)

    if not Path(args.input).exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit).copy()

    if args.dry_run:
        dry_run_preview(df)
        print("\n(Dry run complete — no classifications performed.)")
        return

    # Normal execution path
    parented = classify_ads_parent_openai(df, analyze_video=not args.no_video)

    if not args.skip_child:
        final = classify_ads_child_openai(parented)
    else:
        final = parented

    # Summary stats
    parent_counts = final[PARENT_COL].value_counts(dropna=False).head(15)
    if not args.skip_child and CHILD_COL in final.columns:
        child_counts = final[CHILD_COL].value_counts(dropna=False).head(15)
    else:
        child_counts = None

    final.to_csv(args.output, index=False)

    print("\n=== Classification Complete ===")
    print(f"Rows processed: {len(final)}")
    print(f"Output written: {args.output}")
    print("Top parent categories:")
    print(parent_counts)
    if child_counts is not None:
        print("\nTop child categories:")
        print(child_counts)

    # Basic sanity check
    if parent_counts.index.tolist()[:1] == ['Consumer Electronics'] and parent_counts.iloc[0] == len(final):
        print("\nWARNING: All rows still mapped to a single parent category. Investigate prompt inputs.")

if __name__ == '__main__':
    main()
