import argparse
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sounddevice as sd

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RATE = 16000
BLOCK_LEN = 512
BLOCK_SHIFT = 128


def _discover_pipewire_ports(prefix: str, direction_flag: str) -> list[str]:
    res = subprocess.run(["pw-link", direction_flag], capture_output=True, text=True)
    if res.returncode != 0:
        return []
    return [p.strip() for p in res.stdout.splitlines() if p.strip().startswith(prefix)]


class DTLNStreamEngine:
    """Real-time DTLN two-stage ONNX speech enhancement engine."""

    def __init__(
        self,
        model_1_path: str | Path,
        model_2_path: str | Path,
        in_dev: int | None = 1,
        out_dev: int | None = 0,
        bluez_prefix: str = "bluez_input.",
        sink_prefix: str = "alsa_output.",
        manage_pipewire: bool = True,
    ):
        self.model_1_path = str(model_1_path)
        self.model_2_path = str(model_2_path)
        self.in_dev = in_dev
        self.out_dev = out_dev
        self.bluez_prefix = bluez_prefix
        self.sink_prefix = sink_prefix
        self.manage_pipewire = manage_pipewire
        self.running = False

        self.in_buffer = np.zeros(BLOCK_LEN, dtype=np.float32)
        self.out_buffer = np.zeros(BLOCK_LEN, dtype=np.float32)

        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
        self.input_fifo = np.zeros(0, dtype=np.float32)
        self.output_fifo = np.zeros(0, dtype=np.float32)

        self.recent_in_rms = 1e-6
        self.recent_out_rms = 1e-6

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess_1 = ort.InferenceSession(self.model_1_path, opts, providers=["CPUExecutionProvider"])
        self.sess_2 = ort.InferenceSession(self.model_2_path, opts, providers=["CPUExecutionProvider"])

        self.in1_names = [i.name for i in self.sess_1.get_inputs()]
        self.in2_names = [i.name for i in self.sess_2.get_inputs()]
        self.inputs_1 = {
            self.in1_names[0]: np.zeros((1, 1, 257), dtype=np.float32),
            self.in1_names[1]: np.zeros((1, 2, 128, 2), dtype=np.float32),
        }
        self.inputs_2 = {
            self.in2_names[0]: np.zeros((1, 1, BLOCK_LEN), dtype=np.float32),
            self.in2_names[1]: np.zeros((1, 2, 128, 2), dtype=np.float32),
        }
        print("Loaded DTLN ONNX models.")

    def process_block(self, chunk: np.ndarray) -> np.ndarray:
        if len(chunk) < BLOCK_SHIFT:
            chunk = np.pad(chunk, (0, BLOCK_SHIFT - len(chunk)))
        else:
            chunk = chunk[:BLOCK_SHIFT]

        self.in_buffer[:-BLOCK_SHIFT] = self.in_buffer[BLOCK_SHIFT:]
        self.in_buffer[-BLOCK_SHIFT:] = chunk

        in_fft = np.fft.rfft(self.in_buffer)
        in_mag = np.abs(in_fft).reshape(1, 1, -1).astype(np.float32)
        in_phase = np.angle(in_fft).astype(np.float32)

        # Stage 1: STFT magnitude mask
        self.inputs_1[self.in1_names[0]] = in_mag
        out_mask, state_1 = self.sess_1.run(None, self.inputs_1)
        self.inputs_1[self.in1_names[1]] = state_1

        est_block = np.fft.irfft(in_mag * out_mask * np.exp(1j * in_phase)).reshape(1, 1, -1).astype(np.float32)

        # Stage 2: time-domain refinement
        self.inputs_2[self.in2_names[0]] = est_block
        out_block, state_2 = self.sess_2.run(None, self.inputs_2)
        self.inputs_2[self.in2_names[1]] = state_2

        self.out_buffer[:-BLOCK_SHIFT] = self.out_buffer[BLOCK_SHIFT:]
        self.out_buffer[-BLOCK_SHIFT:] = 0.0
        self.out_buffer += np.squeeze(out_block)

        return np.clip(self.out_buffer[:BLOCK_SHIFT].copy(), -1.0, 1.0)

    def _pipewire_watchdog(self):
        if shutil.which("pw-link") is None:
            print("pw-link not found; skipping PipeWire link management.")
            return

        while self.running:
            try:
                bt_ports = _discover_pipewire_ports(self.bluez_prefix, "-o")
                sink_ports = _discover_pipewire_ports(self.sink_prefix, "-i")
                bt_fl = next((p for p in bt_ports if p.endswith("output_FL")), None)
                bt_fr = next((p for p in bt_ports if p.endswith("output_FR")), None)
                sink_fl = next((p for p in sink_ports if p.endswith("playback_FL")), None)
                sink_fr = next((p for p in sink_ports if p.endswith("playback_FR")), None)

                if bt_fl and sink_fl:
                    subprocess.run(["pw-link", "-d", bt_fl, sink_fl], capture_output=True)
                if bt_fr and sink_fr:
                    subprocess.run(["pw-link", "-d", bt_fr, sink_fr], capture_output=True)

                res_in = subprocess.run(["pw-link", "-i"], capture_output=True, text=True)
                for port in res_in.stdout.splitlines():
                    p = port.strip()
                    if ("portaudio" in p.lower() or "python" in p.lower()) and "playback" not in p.lower():
                        if bt_fl:
                            subprocess.run(["pw-link", bt_fl, p], capture_output=True)
                        if bt_fr:
                            subprocess.run(["pw-link", bt_fr, p], capture_output=True)

                res_out = subprocess.run(["pw-link", "-o"], capture_output=True, text=True)
                for port in res_out.stdout.splitlines():
                    p = port.strip()
                    if ("portaudio" in p.lower() or "python" in p.lower()) and "capture" not in p.lower():
                        if sink_fl and ("fl" in p.lower() or "1" in p.lower()):
                            subprocess.run(["pw-link", p, sink_fl], capture_output=True)
                        if sink_fr and ("fr" in p.lower() or "2" in p.lower()):
                            subprocess.run(["pw-link", p, sink_fr], capture_output=True)
            except subprocess.SubprocessError as exc:
                print(f"PipeWire watchdog error: {exc}")
            time.sleep(0.5)

    def start_loop(self):
        self.running = True

        if self.manage_pipewire:
            for cmd in (["amixer", "set", "Headphone", "100%"], ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "1.0"]):
                if shutil.which(cmd[0]) is not None:
                    subprocess.run(cmd, capture_output=True)
            threading.Thread(target=self._pipewire_watchdog, daemon=True).start()

        def in_callback(indata, frames, time_info, status):
            in_mono = np.mean(indata, axis=1).astype(np.float32) if indata.shape[1] > 1 else indata[:, 0].astype(np.float32)
            self.recent_in_rms = float(np.sqrt(np.mean(in_mono ** 2) + 1e-9))
            self.input_fifo = np.concatenate([self.input_fifo, in_mono])
            while len(self.input_fifo) >= BLOCK_SHIFT:
                chunk = self.input_fifo[:BLOCK_SHIFT]
                self.input_fifo = self.input_fifo[BLOCK_SHIFT:]
                try:
                    self.audio_queue.put_nowait(self.process_block(chunk))
                except queue.Full:
                    pass

        def out_callback(outdata, frames, time_info, status):
            while len(self.output_fifo) < frames:
                try:
                    self.output_fifo = np.concatenate([self.output_fifo, self.audio_queue.get_nowait()])
                except queue.Empty:
                    break

            if len(self.output_fifo) >= frames:
                send = self.output_fifo[:frames]
                self.output_fifo = self.output_fifo[frames:]
            else:
                send = np.pad(self.output_fifo, (0, frames - len(self.output_fifo)))
                self.output_fifo = np.zeros(0, dtype=np.float32)

            self.recent_out_rms = float(np.sqrt(np.mean(send ** 2) + 1e-9))
            for ch in range(outdata.shape[1]):
                outdata[:, ch] = send

        in_s = sd.InputStream(samplerate=SAMPLE_RATE, device=self.in_dev, channels=1, callback=in_callback)
        out_s = sd.OutputStream(samplerate=SAMPLE_RATE, device=self.out_dev, channels=2, callback=out_callback)

        print(f"DTLN stream active (in={self.in_dev}, out={self.out_dev}). Press Ctrl+C to stop.")
        with in_s, out_s:
            try:
                while self.running:
                    in_db = 20 * np.log10(self.recent_in_rms)
                    out_db = 20 * np.log10(self.recent_out_rms)
                    cut_db = in_db - out_db

                    if cut_db > 4.0 and in_db > -45.0:
                        status_str = f"attenuating (-{cut_db:.1f} dB)"
                    elif in_db <= -50.0:
                        status_str = "idle"
                    else:
                        status_str = "speech pass"

                    bar_len = int(max(0, min(20, (in_db + 60) / 3)))
                    meter = "#" * bar_len + "-" * (20 - bar_len)
                    sys.stdout.write(
                        f"\rIn: {in_db:5.1f} dB [{meter}] Out: {out_db:5.1f} dB | Cut: {cut_db:+.1f} dB | {status_str}   "
                    )
                    sys.stdout.flush()
                    time.sleep(0.15)
            except KeyboardInterrupt:
                self.running = False
                print("\nStopped.")


def main():
    parser = argparse.ArgumentParser(description="Real-time DTLN audio stream engine")
    parser.add_argument("--input", type=int, default=1, help="Input device index")
    parser.add_argument("--output", type=int, default=0, help="Output device index")
    parser.add_argument("--bluez-prefix", default="bluez_input.", help="PipeWire Bluetooth source port prefix")
    parser.add_argument("--sink-prefix", default="alsa_output.", help="PipeWire output sink port prefix")
    parser.add_argument("--no-pipewire", action="store_true", help="Disable PipeWire link management")
    args = parser.parse_args()

    dtln_dir = ROOT / "checkpoints" / "dtln"
    streamer = DTLNStreamEngine(
        model_1_path=dtln_dir / "dtln_1.onnx",
        model_2_path=dtln_dir / "dtln_2.onnx",
        in_dev=args.input,
        out_dev=args.output,
        bluez_prefix=args.bluez_prefix,
        sink_prefix=args.sink_prefix,
        manage_pipewire=not args.no_pipewire,
    )
    streamer.start_loop()


if __name__ == "__main__":
    main()
