"""Rule-based pause prediction for natural-sounding audiobook narration."""

from __future__ import annotations

from vietnamese_audiobook_text_frontend.schemas import SentenceRecord
from audio_stitcher.schemas import PauseConfig


def predict_pause(
    record: SentenceRecord,
    is_last_sentence: bool = False,
    config: PauseConfig | None = None,
) -> float:
    """Predict pause duration after a sentence.

    Args:
        record: The sentence record containing metadata.
        is_last_sentence: Whether this is the last sentence in the audiobook.
        config: Pause configuration. If None, uses defaults.

    Returns:
        Pause duration in seconds.
    """

    if config is None:
        config = PauseConfig()

    # Silence at the end of audiobook
    if is_last_sentence:
        return config.pause_paragraph

    # Title or section header gets longer pause
    if record.is_title:
        return config.pause_title

    # Dialogue line
    if record.is_dialogue:
        return config.pause_dialogue

    # Paragraph boundary gets longest pause
    if record.is_paragraph_end:
        return config.pause_paragraph

    # Period, question, exclamation
    if record.ending_punctuation in (".", "?", "!"):
        return config.pause_period

    # Semicolon or colon
    if record.ending_punctuation in (";", ":"):
        return config.pause_semicolon

    # Comma
    if record.ending_punctuation == ",":
        return config.pause_comma

    # Default pause for other cases
    return config.pause_default
