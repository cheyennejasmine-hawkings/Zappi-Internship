"""Helper functions for mapping AdClarity categories to Zappi child categories.

This module provides:
 - Normalization utilities
 - Alias expansion
 - Fast path deterministic mapping (exact/alias/token containment)
 - Heuristic scoring for baseline / enriched prompts
 - Lightweight fallback classification when no LLM available

The design deliberately avoids heavy external deps beyond standard library + pandas (optional).
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Set
from collections import Counter
import os

NORMALIZE_RE = re.compile(r"[^a-z0-9\s]+")

def normalize(text: str) -> str:
    if not text:
        return ""
    t = text.lower()
    t = NORMALIZE_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def tokenize(text: str) -> List[str]:
    return [tok for tok in normalize(text).split() if tok]

def load_alias_map(path: str) -> Dict[str, List[str]]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict):
                return {normalize(k): [normalize(v) for v in vals] for k, vals in data.items() if isinstance(vals, list)}
    except Exception:
        return {}
    return {}

def flatten_zappi_children(zappi_child_map: Dict[str, List[str]]) -> List[str]:
    out = []
    for lst in zappi_child_map.values():
        out.extend(lst)
    return out

@dataclass
class FastMapResult:
    matched: Optional[str]
    candidates: List[str]
    reason: str
    deterministic: bool

def fast_map_adclarity_category(
    adclarity_cat: str,
    zappi_child_map: Dict[str, List[str]],
    alias_map: Dict[str, List[str]] | None = None,
    min_overlap_tokens: int = 2
) -> FastMapResult:
    """Attempt deterministic or near-deterministic mapping from an AdClarity category string.
    Strategy:
      1. Exact normalized match
      2. Alias expansion (if alias matches exactly one child)
      3. Containment (adclarity string contained in child or vice versa) unique
      4. Token overlap >= min_overlap_tokens resulting in single candidate
    Returns FastMapResult with matched or list of candidates if ambiguous.
    """
    if not adclarity_cat:
        return FastMapResult(None, [], "empty_input", False)
    norm = normalize(adclarity_cat)
    all_children = flatten_zappi_children(zappi_child_map)
    norm_children = {c: normalize(c) for c in all_children}

    # 1. Exact match
    for original, nrm in norm_children.items():
        if nrm == norm:
            return FastMapResult(original, [original], "exact_match", True)

    # 2. Alias expansion
    if alias_map:
        for child, aliases in alias_map.items():
            if norm in aliases:
                # resolve child by matching alias key or treat child as already normalized name
                # Attempt to find original child string
                for orig, nrm in norm_children.items():
                    if normalize(child) == nrm:
                        return FastMapResult(orig, [orig], "alias_match", True)
                return FastMapResult(child, [child], "alias_match_raw", True)

    # 3. Containment unique
    contain_matches = [orig for orig, nrm in norm_children.items() if norm in nrm or nrm in norm]
    if len(contain_matches) == 1:
        return FastMapResult(contain_matches[0], contain_matches, "containment_unique", True)
    if len(contain_matches) > 1:
        return FastMapResult(None, contain_matches, "containment_ambiguous", False)

    # 4. Token overlap
    tokens = set(tokenize(norm))
    if not tokens:
        return FastMapResult(None, [], "no_tokens", False)
    overlap_scores = []
    for orig, nrm in norm_children.items():
        child_tokens = set(tokenize(nrm))
        overlap = tokens & child_tokens
        if len(overlap) >= min_overlap_tokens:
            overlap_scores.append((orig, len(overlap), len(overlap)/max(1, len(child_tokens))))
    if len(overlap_scores) == 1:
        return FastMapResult(overlap_scores[0][0], [overlap_scores[0][0]], "token_overlap_unique", False)
    elif len(overlap_scores) > 1:
        # Sort by overlap count desc then ratio
        overlap_scores.sort(key=lambda x: (x[1], x[2]), reverse=True)
        top = [o[0] for o in overlap_scores[:5]]
        return FastMapResult(None, top, "token_overlap_ambiguous", False)

    return FastMapResult(None, [], "no_match", False)

def heuristic_classify(prompt: str, zappi_children: List[str]) -> Optional[str]:
    """Very lightweight heuristic: choose child category with max token overlap."""
    if not prompt:
        return None
    prompt_tokens = set(tokenize(prompt))
    best = None
    best_score = 0
    for child in zappi_children:
        ctoks = set(tokenize(child))
        overlap = prompt_tokens & ctoks
        # weight by overlap size (avoid zero)
        score = len(overlap)
        if score > best_score:
            best_score = score
            best = child
    return best if best_score > 0 else None

def compute_confidence(path: str, deterministic: bool, changed: bool) -> float:
    if path == 'fast' and deterministic:
        return 1.0
    if path.startswith('baseline') and not changed:
        return 0.6 if deterministic else 0.55
    if 'enriched' in path and changed:
        return 0.75
    return 0.5

def summarize_objects(objs: List[Dict[str, any]], limit: int = 8) -> str:
    seen = []
    for o in objs:
        name = o.get('name') or o.get('object')
        if name and name not in seen:
            seen.append(name)
        if len(seen) >= limit:
            break
    return ", ".join(seen)

def summarize_captions(caps: List[Dict[str, any]], limit: int = 2, max_len: int = 140) -> str:
    out = []
    for c in caps:
        txt = (c.get('text') or '').strip()
        if not txt:
            continue
        out.append(txt)
        if len(out) >= limit:
            break
    joined = ' || '.join(out)
    if len(joined) > max_len:
        joined = joined[:max_len].rsplit(' ',1)[0] + '…'
    return joined
