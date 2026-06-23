"""Flask demo app to upload TXT/PDF and produce audiobook WAV."""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request, send_file, url_for, redirect

# Make sure src is importable
ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vietnamese_audiobook_text_frontend.pipeline import build_sentence_records
from vietnamese_tts.engine import VietnameseTTSEngine
from vietnamese_tts.generator import AudiobookGenerator
from audio_stitcher import stitch_audiobook, PauseConfig

import PyPDF2

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)

app = Flask(__name__, template_folder=str(Path(__file__).resolve().parent / "templates"))


def extract_text_from_pdf(file_stream) -> str:
    try:
        reader = PyPDF2.PdfReader(file_stream)
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    except Exception as exc:
        LOGGER.error("PDF extraction failed: %s", exc)
        return ""


@app.route("/", methods=["GET"])
def index():
    return render_template("upload.html")


@app.route("/upload", methods=["POST"])
def upload():
    uploaded = request.files.get("file")
    style = request.form.get("style", "normal")
    if not uploaded:
        return "No file uploaded", 400

    suffix = Path(uploaded.filename).suffix.lower()
    if suffix == ".pdf":
        text = extract_text_from_pdf(uploaded.stream)
    elif suffix == ".txt":
        text = uploaded.stream.read().decode("utf-8")
    else:
        return "Unsupported file type", 400

    if not text.strip():
        return "Uploaded file contained no extractable text.", 400

    # Build sentence records
    source_id = f"upload-{uuid4().hex[:8]}"
    records = build_sentence_records(source_id, text)

    # Prepare output dirs
    workdir = Path(tempfile.mkdtemp(prefix="audiobook_demo_"))
    audio_dir = workdir / "audio" / style
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_wav = workdir / "audiobook.wav"

    # Synthesize per-sentence
    engine = VietnameseTTSEngine()
    generator = AudiobookGenerator(engine=engine, style=style)
    generator.generate_records(records, audio_dir)

    # Stitch with default pause config
    stitch_audiobook(records, audio_dir, output_wav, pause_config=PauseConfig())

    return send_file(str(output_wav), as_attachment=True, download_name="audiobook.wav")


if __name__ == "__main__":
    app.run(port=5000, debug=False)
