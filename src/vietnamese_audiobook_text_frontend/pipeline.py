"""Sentence-record construction pipeline."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from vietnamese_audiobook_text_frontend.cleaner import clean_text
from vietnamese_audiobook_text_frontend.normalizer import normalize_text
from vietnamese_audiobook_text_frontend.schemas import SentenceRecord
from vietnamese_audiobook_text_frontend.segmenter import split_paragraphs, split_sentences

_DIALOGUE_MARKERS = ("—", "–", "-")


def make_record_id(source_id: str, paragraph_id: int, sentence_id: int, raw_text: str) -> str:
    """Create a stable deterministic sentence identifier."""

    payload = f"{source_id}|{paragraph_id}|{sentence_id}|{raw_text}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _ending_punctuation(text: str) -> str | None:
    stripped = text.rstrip()
    if stripped.endswith("..."):
        return "..."
    if stripped and stripped[-1] in {".", "?", "!", "…"}:
        return stripped[-1]
    return None


def _is_title(text: str) -> bool:
    ending = _ending_punctuation(text)
    word_count = len(re.findall(r"\w+", text, flags=re.UNICODE))
    return ending is None and word_count <= 10


def _is_dialogue(text: str) -> bool:
    return text.lstrip().startswith(_DIALOGUE_MARKERS)


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\wÀ-ỹĐđ]+\b", text, flags=re.UNICODE))


def build_sentence_records(
    source_id: str,
    text: str,
    abbreviations_path: str | Path | None = None,
) -> list[SentenceRecord]:
    """Clean, segment, normalize, and structure one source text."""

    cleaned_document = clean_text(text)
    records: list[SentenceRecord] = []
    paragraphs = split_paragraphs(cleaned_document)

    for paragraph_index, paragraph in enumerate(paragraphs, start=1):
        sentences = split_sentences(paragraph)
        for sentence_index, sentence in enumerate(sentences, start=1):
            cleaned_sentence = clean_text(sentence)
            normalization = normalize_text(cleaned_sentence, abbreviations_path=abbreviations_path)
            records.append(
                SentenceRecord(
                    record_id=make_record_id(
                        source_id,
                        paragraph_index,
                        sentence_index,
                        cleaned_sentence,
                    ),
                    source_id=source_id,
                    paragraph_id=paragraph_index,
                    sentence_id=sentence_index,
                    raw_text=sentence,
                    cleaned_text=cleaned_sentence,
                    normalized_text=normalization.normalized_text,
                    word_count=_word_count(normalization.normalized_text),
                    character_count=len(normalization.normalized_text),
                    ending_punctuation=_ending_punctuation(cleaned_sentence),
                    is_paragraph_end=sentence_index == len(sentences),
                    is_title=_is_title(cleaned_sentence),
                    is_dialogue=_is_dialogue(cleaned_sentence),
                    normalization_actions=normalization.actions,
                    warnings=normalization.warnings,
                )
            )
    return records
