import subprocess

INPUT_DEVICE = "alsa_input.pci-0000_06_00.6.HiFi__Mic1__source"

OUTPUT_DEVICE = subprocess.check_output(
    ["pactl", "get-default-sink"],
    text=True
).strip() + ".monitor"

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_DURATION = 1
