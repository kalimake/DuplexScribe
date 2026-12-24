# Local Dual-Stream Transcriber

A lightweight, offline speech-to-text application for Linux that captures microphone input and computer playback independently and transcribes both using Moonshine.

Designed for conversations on Discord, browser calls, meetings, and other applications that use the system audio output. No Discord bot, cloud transcription service, or API key is required.

## Features

- Separate `INPUT` and `OUTPUT` transcription streams.
- Moonshine v2 Small Streaming Q8 model running locally on the CPU.
- Continuous audio capture through PipeWire's PulseAudio-compatible interface (or PulseAudio).
- Independent capture threads and a shared inference queue.
- Fixed one-minute audio buffers; microphone audio is decoded in shorter, overlapping portions to improve recognition.
- Adaptive microphone amplification and retry logic for decoder repetition errors.
- Hourly text files in `~/transcriptions/`, with existing files appended rather than overwritten.
- Optional systemd user service for background operation.
- Graceful shutdown that attempts to process remaining buffered speech.

## Example

```text
[14:01:00] INPUT: Can you hear me?
[14:01:00] OUTPUT: Yes, I can hear you.
[14:02:00] INPUT: Great, let's get started.
```

Both audio sources are captured independently, so the labels do not depend on AI speaker identification.

## Requirements

- Linux with PipeWire and its PulseAudio compatibility layer, or PulseAudio
- Python 3
- `parec` and `pactl`
- NumPy
- `transcribe-cpp` 0.6.0
- Moonshine Streaming Small Q8_0 GGUF model

The application has been developed and tested on Arch Linux (x86-64) using Python 3.14. Other distributions may work, but have not been tested. An NVIDIA GPU is not required.

## Installation

### 1. Install system dependencies

On Arch Linux, assuming your audio server is already configured:

```bash
sudo pacman -S --needed python python-pip libpulse curl git
```

On other distributions, install the equivalent packages providing Python, `parec`, and `pactl`. Verify that your audio server is running:

```bash
pactl info
```

### 2. Clone and set up the project

Clone this repository using its Git URL, then enter the project directory. The service example below assumes the directory is `~/projects/transcriber`.

```bash
mkdir -p ~/projects
cd ~/projects
# git clone <repository-url> transcriber
cd transcriber

python -m venv .venv
source .venv/bin/activate
pip install numpy transcribe-cpp==0.6.0
```

If the repository includes a `requirements.txt` file, you can install from it instead:

```bash
pip install -r requirements.txt
```

### 3. Download the model

The model is not included in the Git repository. Its download size is approximately 199 MB.

```bash
mkdir -p models

curl -L --fail -C - \
  https://huggingface.co/handy-computer/moonshine-streaming-small-gguf/resolve/main/moonshine-streaming-small-Q8_0.gguf \
  -o models/moonshine-streaming-small-Q8_0.gguf
```

For model details, see the [Moonshine model documentation](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/moonshine-streaming-small.md).

### 4. Configure audio devices

List available audio sources:

```bash
pactl list short sources
pactl get-default-source
pactl get-default-sink
```

Open `config.py` and replace `INPUT_DEVICE` with the microphone source name from your computer. Do not use a `.monitor` source for the microphone.

The default playback device is detected at startup and its `.monitor` source is used for OUTPUT.

The expected audio format is 16 kHz, mono, signed 16-bit PCM. The microphone gain adjustment is performed inside the transcription application and does not change your system microphone volume.

## Transcript storage

Transcripts are saved locally under:

```text
~/transcriptions/
├── 2026-12-24_13-00.txt
├── 2026-12-24_14-00.txt
└── 2026-12-24_15-00.txt
```

Each completed audio segment is assigned to an hourly file using its completion timestamp. Files are appended to, including after service restarts in the same hour. Empty hours do not create files.

## Architecture

```text
 Microphone (INPUT)       System playback (OUTPUT)
         |                          |
         v                          v
      parec                       parec
         |                          |
         v                          v
  Capture thread              Capture thread
         |                          |
         +----------+---------------+
                    |
                    v
               Audio queue
                    |
                    v
         Shared Moonshine CPU model
                    |
                    v
          Timestamped hourly files
```

The application loads one model and processes queued audio segments sequentially while the capture threads continue collecting audio. Model weights and temporary PCM buffers remain in memory during operation.

## Privacy and limitations

- The primary transcript is plain text stored locally. Printed transcript lines also appear in the systemd journal.
- The current diagnostic fallback may write a single overwritten `input_failed.wav` file when a microphone segment produces very little text. It is not an accumulating recording archive, but it can contain private speech. Remove it when no longer needed.
- This application captures the selected system playback device, not just Discord. Multiple remote speakers share the OUTPUT label; they are not individually identified.
- The model is English-focused. Transcription accuracy is not guaranteed.
- Microphone and playback device selection is not automatically updated during an active session.
- An unexpected crash or forced shutdown can lose buffered audio that has not yet been transcribed.
- Obtain consent from conversation participants before recording or transcribing their speech.

Do not commit private recordings, transcripts, logs, model weights, or the virtual environment. Use the repository's `.gitignore`.

## Dependencies and credits

- [Moonshine](https://github.com/moonshine-ai/moonshine) — speech recognition model
- [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) — GGUF model inference
- [PipeWire](https://pipewire.org/) — Linux audio routing
- [NumPy](https://numpy.org/) — audio array processing
