"""Dual-source, local Moonshine transcription. Requires existing config/audio_capture."""
import queue
import re
import signal
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from audio_capture import AudioCapture
from config import INPUT_DEVICE, OUTPUT_DEVICE, SAMPLE_RATE

MODEL_PATH = Path(__file__).resolve().parent / "models/moonshine-streaming-small-Q8_0.gguf"
OUTPUT_DIR = Path.home() / "transcriptions"

# Preserve the longer context for clean system audio. Use the shorter
# context that performed well in the microphone's recorded-audio test.
SETTINGS = {
    "INPUT": {"minimum": 60, "maximum": 60, "pause": 1.0, "threshold": 0.003},
    "OUTPUT": {"minimum": 60, "maximum": 60, "pause": 1.0, "threshold": 0.002},
}
OVERLAP_SECONDS = 1.5
FRAME_SIZE = int(SAMPLE_RATE * 0.02)
MIC_TARGET = 0.08  # 90th-percentile frame RMS, approximately -22 dBFS
MIC_MAX_GAIN = 12.0  # about +21.6 dB
QUEUE_LIMIT = 16


def frame_levels(audio):
    count = len(audio) // FRAME_SIZE
    if not count:
        return np.array([np.sqrt(np.mean(audio * audio))]) if len(audio) else np.zeros(1)
    frames = audio[:count * FRAME_SIZE].reshape(count, FRAME_SIZE)
    return np.sqrt(np.mean(frames * frames, axis=1))


def dbfs(value):
    return 20 * np.log10(max(float(value), 1e-12))


def prepare_audio(label, audio):
    levels = frame_levels(audio)
    rms90 = float(np.percentile(levels, 90))
    gain = 1.0
    if label == "INPUT" and rms90 > 0:
        gain = min(MIC_MAX_GAIN, max(1.0, MIC_TARGET / rms90))
        # A transient peak no longer prevents boosting the rest of the speech.
        audio = np.clip(audio * gain, -0.98, 0.98)
    return np.ascontiguousarray(audio, dtype=np.float32), rms90, gain


def remove_overlap(previous, current):
    pattern = r"\w+(?:['’]\w+)*"
    old = re.findall(pattern, previous.lower())
    matches = list(re.finditer(pattern, current))
    new = [m.group().lower() for m in matches]
    # Conservative: avoid removing a single repeated word or short phrase.
    for n in range(min(len(old), len(new), 15), 2, -1):
        if old[-n:] == new[:n]:
            return current[matches[n - 1].end():].lstrip(" ,.!?;:-")
    return current


def capture_audio(label, capture, jobs, stop, failed, consumer_failed):
    cfg = SETTINGS[label]
    frames = []
    sample_count = new_samples = quiet = 0
    has_overlap = False

    def submit(forced=False):
        nonlocal frames, sample_count, new_samples, quiet, has_overlap
        if not new_samples:
            return
        audio = np.concatenate(frames)
        item = (label, audio, datetime.now(), has_overlap)
        # If the consumer falls behind, stop capture explicitly rather than
        # silently discarding the current segment. Let the queue drain.
        while not consumer_failed.is_set():
            try:
                jobs.put(item, timeout=0.5)
                break
            except queue.Full:
                if not stop.is_set():
                    print(f"ERROR {label}: inference queue full; stopping capture to drain pending audio.", flush=True)
                    failed.set()
                    stop.set()
        else:
            return

        if forced:
            tail = audio[-int(SAMPLE_RATE * OVERLAP_SECONDS):].copy()
            frames = [tail]
            sample_count = len(tail)
            has_overlap = True
        else:
            frames = []
            sample_count = 0
            has_overlap = False
        new_samples = quiet = 0

    try:
        while not stop.is_set():
            audio = capture.read()
            if audio is None:
                if not stop.is_set():
                    print(f"ERROR {label}: audio capture ended unexpectedly.", flush=True)
                    failed.set()
                    stop.set()
                break

            # Quiet frames are retained. Energy is used ONLY to choose cuts.
            for offset in range(0, len(audio), FRAME_SIZE):
                frame = audio[offset:offset + FRAME_SIZE]
                frames.append(frame)
                sample_count += len(frame)
                new_samples += len(frame)
                rms = float(np.sqrt(np.mean(frame * frame)))
                quiet = quiet + len(frame) if rms < cfg["threshold"] else 0
                if (sample_count >= cfg["minimum"] * SAMPLE_RATE
                        and quiet >= cfg["pause"] * SAMPLE_RATE):
                    submit()
                elif sample_count >= cfg["maximum"] * SAMPLE_RATE:
                    submit()

    except Exception as exc:
        failed.set()
        stop.set()
        print(f"ERROR {label}: capture failure: {exc!r}", flush=True)
    finally:
        # Flush any audio already collected, including when stopped manually.
        try:
            if not consumer_failed.is_set():
                submit()
        except Exception as exc:
            failed.set()
            stop.set()
            print(f"ERROR {label}: could not flush final audio: {exc!r}", flush=True)
        finally:
            capture.stop()

def run_once(model, audio):
    from transcribe_cpp.errors import OutputRepetition

    try:
        with model.session() as session:
            return session.run(
                audio, language="en"
            ).text.strip()

    except OutputRepetition:
        duration = len(audio) / SAMPLE_RATE

        print(
            f"Repetition detected in {duration:.1f}s segment.",
            flush=True
        )

        if duration <= 5:
            print("Unable to recover segment.", flush=True)
            return ""

        middle = len(audio) // 2
        overlap = int(SAMPLE_RATE * 0.35)

        left = run_once(
            model, audio[:middle + overlap]
        )

        right = run_once(
            model, audio[middle - overlap:]
        )

        return " ".join(
            part for part in (left, right) if part
        )


def recognize(model, label, raw_audio):
    if label == "OUTPUT":
        audio, rms90, gain = prepare_audio(label, raw_audio)
        text = run_once(model, audio) if np.any(audio) else ""
        return text, rms90, gain, False

    parts = []
    gains = []
    rms90 = float(np.percentile(frame_levels(raw_audio), 90))

    size = 20 * SAMPLE_RATE
    padding = SAMPLE_RATE

    for offset in range(0, len(raw_audio), size):
        begin = max(0, offset - padding)
        end = min(len(raw_audio), offset + size + padding)

        piece = raw_audio[begin:end]
        audio, level, gain = prepare_audio("INPUT", piece)
        gains.append(gain)

        text = run_once(model, audio) if np.any(audio) else ""

        print(
            f"INPUT CHUNK: {len(piece)/SAMPLE_RATE:.1f}s | "
            f"gain={gain:.1f}x | words={len(text.split())}",
            flush=True
        )

        if text:
            parts.append(text)

    text = " ".join(parts)

    if len(text.split()) <= 5 and np.any(raw_audio):
        import wave

        path = Path(__file__).resolve().parent / "input_failed.wav"

        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(
                (np.clip(raw_audio, -1, 32767/32768)
                 * 32768).astype("<i2").tobytes()
            )

        print(f"Low-yield INPUT saved for diagnosis: {path}", flush=True)

    return text, rms90, max(gains, default=1.0), False


def main():
    from transcribe_cpp import Model

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = queue.Queue(maxsize=QUEUE_LIMIT)
    stop = threading.Event()
    failed = threading.Event()
    consumer_failed = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    previous = {"INPUT": "", "OUTPUT": ""}
    captures = [
        ("INPUT", AudioCapture(INPUT_DEVICE)),
        ("OUTPUT", AudioCapture(OUTPUT_DEVICE)),
    ]
    threads = []
    started = []

    try:
        with Model(str(MODEL_PATH), backend="cpu") as model:
            try:
                for label, capture in captures:
                    capture.start()
                    started.append(capture)
                    thread = threading.Thread(
                        name=f"capture-{label}", target=capture_audio,
                        args=(label, capture, jobs, stop, failed, consumer_failed),
                    )
                    thread.start()
                    threads.append(thread)

                print(f"Transcription started; saving to {OUTPUT_DIR}", flush=True)
                print(f"INPUT device: {INPUT_DEVICE}; OUTPUT device: {OUTPUT_DEVICE}", flush=True)

                while any(t.is_alive() for t in threads) or not jobs.empty():
                    try:
                        label, audio, captured_at, overlap = jobs.get(timeout=0.5)
                    except queue.Empty:
                        continue

                    begin = time.monotonic()
                    raw_text, rms90, gain, retried = recognize(model, label, audio)
                    text = raw_text
                    # Prefer preserving microphone words over removing repeats.
                    # OUTPUT retains conservative overlap cleanup.
                    if label == "OUTPUT" and overlap:
                        text = remove_overlap(previous[label], text)
                    previous[label] = raw_text

                    duration = len(audio) / SAMPLE_RATE
                    print(
                        f"SEGMENT {label}: {duration:.1f}s, speech-level p90={dbfs(rms90):.1f} dBFS, "
                        f"gain={gain:.1f}x, words={len(text.split())}, "
                        f"inference={time.monotonic()-begin:.2f}s, queue={jobs.qsize()}"
                        + (", RETRIED" if retried else "")
                        + (", EMPTY" if not raw_text else ""),
                        flush=True,
                    )

                    if text:
                        filename = OUTPUT_DIR / captured_at.strftime("%Y-%m-%d_%H-00.txt")
                        line = f"[{captured_at:%H:%M:%S}] {label}: {text}"
                        with filename.open("a", encoding="utf-8") as file:
                            file.write(line + "\n")
                        print(line, flush=True)

            except BaseException:
                consumer_failed.set()
                stop.set()
                raise
            finally:
                stop.set()
                # No output file is opened until actual text is available.
                for thread in threads:
                    thread.join()
                # Also close any capture that started before its thread could start.
                for capture in started[len(threads):]:
                    capture.stop()

    finally:
        print("Transcription stopped.", flush=True)

    return 1 if failed.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
