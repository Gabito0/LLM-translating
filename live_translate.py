"""
Live local translation: English speech -> Spanish text on a black screen.

Pipeline:
  microphone -> faster-whisper (speech-to-text) -> NLLB-200 (translation) -> tkinter display

Everything runs fully offline after the first run (which downloads the models
and caches them locally, usually under C:\\Users\\<you>\\.cache).

Run with:  python live_translate.py
Quit with: press Esc, or close the window.
"""

import queue
import threading
import tkinter as tk

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from transformers import pipeline

# ---------------------------------------------------------------------------
# Config — change these if you want a different chunk length or model size.
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000          # required by whisper
CHUNK_SECONDS = 6            # how much audio to transcribe at a time
WHISPER_MODEL_SIZE = "small" # tiny / base / small / medium — small is a good CPU tradeoff
SOURCE_LANG_WHISPER = "en"
NLLB_SRC = "eng_Latn"
NLLB_TGT = "spa_Latn"

# ---------------------------------------------------------------------------
# Models — loaded once at startup.
# ---------------------------------------------------------------------------
print("Loading Whisper model (first run downloads it, then it's cached)...")
whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

print("Loading NLLB translation model (first run downloads it, then it's cached)...")
translator = pipeline(
    "translation",
    model="facebook/nllb-200-distilled-600M",
    src_lang=NLLB_SRC,
    tgt_lang=NLLB_TGT,
    device=-1,  # CPU
)

print("Models loaded. Starting microphone stream...")

# ---------------------------------------------------------------------------
# Audio capture — records fixed-length chunks in a background thread.
# ---------------------------------------------------------------------------
audio_queue = queue.Queue()
text_queue = queue.Queue()  # translated lines go here for the GUI to pick up
stop_event = threading.Event()


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())


def recorder_thread():
    block_size = SAMPLE_RATE * CHUNK_SECONDS
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=block_size,
        callback=audio_callback,
    ):
        while not stop_event.is_set():
            sd.sleep(100)


def processing_thread():
    while not stop_event.is_set():
        try:
            chunk = audio_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        audio = chunk.flatten().astype(np.float32)

        # Skip near-silent chunks so we don't waste time transcribing nothing.
        if np.abs(audio).mean() < 0.003:
            continue

        segments, _ = whisper_model.transcribe(
            audio, language=SOURCE_LANG_WHISPER, vad_filter=True
        )
        english_text = " ".join(seg.text.strip() for seg in segments).strip()

        if not english_text:
            continue

        translated = translator(english_text, max_length=400)[0]["translation_text"]
        text_queue.put(translated)


# ---------------------------------------------------------------------------
# Display — plain black window, big white centered text.
# ---------------------------------------------------------------------------
def run_gui():
    root = tk.Tk()
    root.title("Live Translation")
    root.configure(bg="black")
    root.attributes("-fullscreen", True)

    label = tk.Label(
        root,
        text="Listening...",
        fg="white",
        bg="black",
        font=("Segoe UI", 40),
        wraplength=1000,
        justify="center",
    )
    label.pack(expand=True)

    def quit_app(event=None):
        stop_event.set()
        root.destroy()

    root.bind("<Escape>", quit_app)

    def poll_queue():
        try:
            while True:
                latest = text_queue.get_nowait()
                label.config(text=latest)
        except queue.Empty:
            pass
        if not stop_event.is_set():
            root.after(100, poll_queue)

    poll_queue()
    root.mainloop()


if __name__ == "__main__":
    rec_thread = threading.Thread(target=recorder_thread, daemon=True)
    proc_thread = threading.Thread(target=processing_thread, daemon=True)
    rec_thread.start()
    proc_thread.start()

    run_gui()