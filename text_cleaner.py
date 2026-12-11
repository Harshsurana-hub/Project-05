"""Step 2: Five-stage text cleaning pipeline with exact operation counts."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from ocr_extractor import PageExtraction


@dataclass
class CleanedPage:
    """Cleaned text for a single page."""

    page_number: int
    text: str


@dataclass
class CleaningReport:
    """Summary of the 5-step cleaning pipeline."""

    chars_before: int
    chars_after: int
    before_snippet: str
    step_counts: Dict[str, int]
    cleaned_pages: List[CleanedPage]


# Common page-number line formats produced by OCR
_PAGE_NUM_REGEX = re.compile(
    r"^(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|[-–—]?\s*\d+\s*[-–—]?|\[\s*\d+\s*\])$",
    re.IGNORECASE,
)

# Common OCR artifacts / smart punctuation to normalize to clean ASCII
_NORMALIZE_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": "-",
        "\u00a0": " ",
        "\ufb01": "fi",
        "\ufb02": "fl",
    }
)


def _match_any_pattern(line: str, patterns: List[re.Pattern[str]]) -> bool:
    return any(pat.match(line) for pat in patterns)


def clean_extracted_pages(
    pages: List[PageExtraction],
    header_patterns: List[str] | None = None,
    footer_patterns: List[str] | None = None,
) -> CleaningReport:
    """Clean OCR-extracted pages using exactly the 5 required steps and report counts."""
    raw_full_text = "\n".join(p.text for p in pages)
    chars_before = len(raw_full_text)
    before_snippet = raw_full_text[:320].strip()

    compiled_headers = [
        re.compile(p, re.IGNORECASE) for p in (header_patterns or [])
    ]
    compiled_footers = [
        re.compile(p, re.IGNORECASE) for p in (footer_patterns or [])
    ]

    counts: Dict[str, int] = {
        "Whitespace Removal": 0,
        "Header and Footer Removal": 0,
        "Page Number Removal": 0,
        "Duplicate Text Removal": 0,
        "Text Normalization": 0,
    }

    seen_paragraphs: Set[str] = set()
    cleaned_pages: List[CleanedPage] = []

    for page in pages:
        lines = page.text.splitlines()
        kept_lines: List[str] = []

        for raw_line in lines:
            # 1. Whitespace Removal (trimming & collapsing multi-spaces)
            stripped = re.sub(r"[ \t]+", " ", raw_line).strip()
            removed_ws = len(raw_line) - len(stripped)
            if removed_ws > 0:
                counts["Whitespace Removal"] += removed_ws
            if not stripped:
                counts["Whitespace Removal"] += 1
                continue

            # 2. Header and Footer Removal
            if _match_any_pattern(stripped, compiled_headers) or _match_any_pattern(
                stripped, compiled_footers
            ):
                counts["Header and Footer Removal"] += 1
                continue

            # Also catch minor OCR variations of known header/footer phrases
            lower = stripped.lower()
            if (
                "confidential research report" in lower
                or "internal technical brief" in lower
            ):
                counts["Header and Footer Removal"] += 1
                continue

            # 3. Page Number Removal
            if _PAGE_NUM_REGEX.match(stripped):
                counts["Page Number Removal"] += 1
                continue

            kept_lines.append(stripped)

        # Reconstruct paragraphs (group consecutive lines, split on sentence/topic breaks)
        page_text = "\n".join(kept_lines)

        # 4. Duplicate Text Removal (deduplicate repeated boilerplate/paragraphs >= 40 chars)
        # Split into candidate blocks by double newline or sentence-level boilerplate check
        dedup_lines: List[str] = []
        # Check sliding 2-3 line or sentence blocks, and also full-line duplicates
        # First normalize line breaks inside paragraphs to check paragraph duplicates
        paragraphs = _group_lines_into_paragraphs(kept_lines)
        unique_paragraphs: List[str] = []
        for para in paragraphs:
            key = re.sub(r"\W+", " ", para.lower()).strip()
            if len(key) >= 40 and key in seen_paragraphs:
                counts["Duplicate Text Removal"] += 1
                continue
            if len(key) >= 40:
                seen_paragraphs.add(key)
            unique_paragraphs.append(para)

        page_text = "\n\n".join(unique_paragraphs)

        # 5. Text Normalization (NFKC + smart quotes/ligatures + hyphenated line-break fix)
        normalized, norm_ops = _normalize_text(page_text)
        counts["Text Normalization"] += norm_ops

        cleaned_pages.append(CleanedPage(page_number=page.page_number, text=normalized))

    chars_after = sum(len(cp.text) for cp in cleaned_pages)
    return CleaningReport(
        chars_before=chars_before,
        chars_after=chars_after,
        before_snippet=before_snippet,
        step_counts=counts,
        cleaned_pages=cleaned_pages,
    )


def _group_lines_into_paragraphs(lines: List[str]) -> List[str]:
    """Group OCR lines into logical paragraphs using punctuation and title heuristics."""
    if not lines:
        return []
    paragraphs: List[str] = []
    current: List[str] = []

    for line in lines:
        # Start a new paragraph on numbered section headings like "1. Executive Summary"
        is_heading = bool(re.match(r"^\d+\.\s+[A-Z]", line))
        # Also start a new paragraph if it begins with "Compliance Notice:"
        is_notice = line.startswith("Compliance Notice:")
        if is_heading:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            paragraphs.append(line)
            continue
        if is_notice and current:
            paragraphs.append(" ".join(current))
            current = [line]
            continue

        current.append(line)
        if line.endswith((".", "!", "?")) and len(" ".join(current)) > 160:
            paragraphs.append(" ".join(current))
            current = []

    if current:
        paragraphs.append(" ".join(current))
    return paragraphs


def _normalize_text(text: str) -> Tuple[str, int]:
    """Apply Unicode NFKC normalization, smart punctuation mapping, and count changes."""
    ops = 0
    # Fix hyphenated line breaks like "embed-\nded" -> "embedded"
    fixed_hyphens, hyphen_subs = re.subn(r"(\w)-\s+(\w)", r"\1\2", text)
    ops += hyphen_subs

    nfkc = unicodedata.normalize("NFKC", fixed_hyphens)
    if nfkc != fixed_hyphens:
        ops += sum(1 for a, b in zip(fixed_hyphens, nfkc) if a != b) + abs(
            len(fixed_hyphens) - len(nfkc)
        )

    mapped = nfkc.translate(_NORMALIZE_MAP)
    if mapped != nfkc:
        ops += sum(1 for a, b in zip(nfkc, mapped) if a != b)

    # Collapse any residual spaces
    final = re.sub(r"[ \t]{2,}", " ", mapped).strip()
    return final, ops
