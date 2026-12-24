import subprocess
import numpy as np

from config import SAMPLE_RATE, CHANNELS, CHUNK_DURATION


class AudioCapture:

    def __init__(self, device):
        self.device = device
        self.process = None

    def start(self):
        self.process = subprocess.Popen(
            [
                "parec",
                "--raw",
                f"--device={self.device}",
                "--format=s16le",
                f"--rate={SAMPLE_RATE}",
                f"--channels={CHANNELS}"
            ],
            stdout=subprocess.PIPE,
            start_new_session=True
        )

    def read(self):
        chunk_size = int(
            SAMPLE_RATE * CHUNK_DURATION * CHANNELS * 2
        )

        data = self.process.stdout.read(chunk_size)

        if not data:
            return None

        return np.frombuffer(
            data, dtype="<i2"
        ).astype(np.float32) / 32768.0

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()

                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()

            self.process.stdout.close()
