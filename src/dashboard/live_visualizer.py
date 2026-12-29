import argparse
import queue
import sys
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.edge_engine.rpi_stream_engine import HOP_LEN, N_FFT, NUM_FREQ_BINS, RPiStreamEngine, SAMPLE_RATE

DISPLAY_SAMPLES = SAMPLE_RATE * 2


def _parse_dev(val):
    if val is None or val.strip() == "":
        return None
    try:
        return int(val)
    except ValueError:
        return val.strip()


class LiveANCVisualizer:
    def __init__(self, onnx_model_path: str, input_dev=None, output_dev=None, min_gain: float = 0.02, lookahead: int = 1):
        self.engine = RPiStreamEngine(onnx_model_path=onnx_model_path, min_gain=min_gain, lookahead=lookahead)
        self.input_dev = input_dev
        self.output_dev = output_dev

        self.raw_buffer = np.zeros(DISPLAY_SAMPLES, dtype=np.float32)
        self.enh_buffer = np.zeros(DISPLAY_SAMPLES, dtype=np.float32)

        self.audio_queue = queue.Queue(maxsize=100)
        self.plot_queue = queue.Queue(maxsize=100)
        self.input_fifo = np.zeros(0, dtype=np.float32)
        self.output_fifo = np.zeros(0, dtype=np.float32)

        self.time_axis = np.linspace(-2.0, 0.0, DISPLAY_SAMPLES)
        self.freq_axis = np.linspace(0, SAMPLE_RATE / 2 / 1000, NUM_FREQ_BINS)

    def input_callback(self, indata, frames, time_info, status):
        in_mono = np.mean(indata, axis=1).astype(np.float32) if indata.shape[1] > 1 else indata[:, 0].astype(np.float32)
        self.input_fifo = np.concatenate([self.input_fifo, in_mono])

        while len(self.input_fifo) >= HOP_LEN:
            raw_chunk = self.input_fifo[:HOP_LEN]
            self.input_fifo = self.input_fifo[HOP_LEN:]
            enh_chunk = self.engine.process_frame(raw_chunk)

            try:
                self.audio_queue.put_nowait(enh_chunk)
            except queue.Full:
                pass
            try:
                self.plot_queue.put_nowait((raw_chunk, enh_chunk))
            except queue.Full:
                pass

    def output_callback(self, outdata, frames, time_info, status):
        while len(self.output_fifo) < frames:
            try:
                self.output_fifo = np.concatenate([self.output_fifo, self.audio_queue.get_nowait()])
            except queue.Empty:
                break

        if len(self.output_fifo) >= frames:
            send_data = self.output_fifo[:frames]
            self.output_fifo = self.output_fifo[frames:]
        else:
            send_data = np.pad(self.output_fifo, (0, frames - len(self.output_fifo)))
            self.output_fifo = np.zeros(0, dtype=np.float32)

        for ch in range(outdata.shape[1]):
            outdata[:, ch] = send_data

    def start(self):
        try:
            in_info = sd.query_devices(self.input_dev, "input") if self.input_dev is not None else sd.query_devices(sd.default.device[0], "input")
            in_ch = max(1, min(2, in_info.get("max_input_channels", 1)))
        except (ValueError, sd.PortAudioError):
            self.input_dev = None
            in_ch = max(1, min(2, sd.query_devices(kind="input").get("max_input_channels", 1)))

        try:
            out_info = sd.query_devices(self.output_dev, "output") if self.output_dev is not None else sd.query_devices(sd.default.device[1], "output")
            out_ch = max(1, min(2, out_info.get("max_output_channels", 2)))
        except (ValueError, sd.PortAudioError):
            self.output_dev = None
            out_ch = max(1, min(2, sd.query_devices(kind="output").get("max_output_channels", 2)))

        plt.style.use("dark_background")
        fig = plt.figure(figsize=(13, 7))
        fig.patch.set_facecolor("#0d1117")

        gs = fig.add_gridspec(2, 2, width_ratios=[2.5, 1.2], hspace=0.35, wspace=0.25)
        ax_raw = fig.add_subplot(gs[0, 0])
        ax_enh = fig.add_subplot(gs[1, 0], sharex=ax_raw)
        ax_spec = fig.add_subplot(gs[:, 1])

        ax_raw.set_facecolor("#161b22")
        (line_raw,) = ax_raw.plot(self.time_axis, self.raw_buffer, color="#ff5555", linewidth=1.0, alpha=0.9)
        ax_raw.set_ylim(-1.0, 1.0)
        ax_raw.set_ylabel("Amplitude")
        title_raw = ax_raw.set_title("Raw Input | Level: -inf dB", color="#ff7b72", fontsize=11, loc="left")
        ax_raw.grid(True, color="#30363d", linestyle="--", alpha=0.6)

        ax_enh.set_facecolor("#161b22")
        (line_enh,) = ax_enh.plot(self.time_axis, self.enh_buffer, color="#3fb950", linewidth=1.0, alpha=0.95)
        ax_enh.set_ylim(-1.0, 1.0)
        ax_enh.set_xlabel("Time (s)")
        ax_enh.set_ylabel("Amplitude")
        title_enh = ax_enh.set_title("Filtered Output | Level: -inf dB", color="#56d364", fontsize=11, loc="left")
        ax_enh.grid(True, color="#30363d", linestyle="--", alpha=0.6)

        ax_spec.set_facecolor("#161b22")
        (line_spec_raw,) = ax_spec.plot(self.freq_axis, np.zeros(NUM_FREQ_BINS), color="#ff5555", alpha=0.65, label="Raw")
        (line_spec_enh,) = ax_spec.plot(self.freq_axis, np.zeros(NUM_FREQ_BINS), color="#3fb950", linewidth=1.6, label="Filtered")
        ax_spec.set_ylim(-60, 10)
        ax_spec.set_xlim(0, 8.0)
        ax_spec.set_xlabel("Frequency (kHz)")
        ax_spec.set_ylabel("Magnitude (dB)")
        ax_spec.set_title("Spectrum", fontsize=11)
        ax_spec.grid(True, color="#30363d", linestyle="--", alpha=0.6)
        ax_spec.legend(loc="upper right", facecolor="#161b22", edgecolor="#30363d", fontsize=9)

        fig.suptitle("Real-Time ANC Monitor", fontsize=13)

        in_dev = None if self.input_dev in (None, "default") else self.input_dev
        out_dev = None if self.output_dev in (None, "default") else self.output_dev
        in_stream = sd.InputStream(samplerate=SAMPLE_RATE, device=in_dev, channels=in_ch, callback=self.input_callback)
        out_stream = sd.OutputStream(samplerate=SAMPLE_RATE, device=out_dev, channels=out_ch, callback=self.output_callback)

        window = np.hanning(N_FFT)

        def update_frame(_):
            new_raw, new_enh = [], []
            while not self.plot_queue.empty():
                try:
                    r_c, e_c = self.plot_queue.get_nowait()
                    new_raw.append(r_c)
                    new_enh.append(e_c)
                except queue.Empty:
                    break

            if new_raw:
                flat_raw = np.concatenate(new_raw)
                flat_enh = np.concatenate(new_enh)
                n = len(flat_raw)

                if n < DISPLAY_SAMPLES:
                    self.raw_buffer[:-n] = self.raw_buffer[n:]
                    self.raw_buffer[-n:] = flat_raw
                    self.enh_buffer[:-n] = self.enh_buffer[n:]
                    self.enh_buffer[-n:] = flat_enh
                else:
                    self.raw_buffer = flat_raw[-DISPLAY_SAMPLES:]
                    self.enh_buffer = flat_enh[-DISPLAY_SAMPLES:]

                line_raw.set_ydata(self.raw_buffer)
                line_enh.set_ydata(self.enh_buffer)

                db_raw = 20 * np.log10(np.sqrt(np.mean(flat_raw ** 2) + 1e-9))
                db_enh = 20 * np.log10(np.sqrt(np.mean(flat_enh ** 2) + 1e-9))
                title_raw.set_text(f"Raw Input | Level: {db_raw:.1f} dB")
                title_enh.set_text(f"Filtered Output | Level: {db_enh:.1f} dB (Cut: {db_raw - db_enh:+.1f} dB)")

                spec_r = np.abs(np.fft.rfft(self.raw_buffer[-N_FFT:] * window))
                spec_e = np.abs(np.fft.rfft(self.enh_buffer[-N_FFT:] * window))
                line_spec_raw.set_ydata(20 * np.log10(spec_r + 1e-4))
                line_spec_enh.set_ydata(20 * np.log10(spec_e + 1e-4))

            return line_raw, line_enh, line_spec_raw, line_spec_enh, title_raw, title_enh

        print("Live visualizer running. Close the window or press Ctrl+C to exit.")
        with in_stream, out_stream:
            _ani = animation.FuncAnimation(fig, update_frame, interval=30, blit=False)
            plt.show()


def main():
    parser = argparse.ArgumentParser(description="Live before/after waveform and spectrum monitor")
    parser.add_argument("--input", type=str, default=None, help="Input device index or name")
    parser.add_argument("--output", type=str, default=None, help="Output device index or name")
    parser.add_argument("--model", type=str, default=None, help="Path to ONNX model")
    parser.add_argument("--min-gain", type=float, default=0.02, help="Minimum mask floor")
    args = parser.parse_args()

    if args.model:
        onnx_path = Path(args.model)
    else:
        onnx_path = ROOT / "checkpoints" / "anc_model_int8.onnx"
        if not onnx_path.exists():
            onnx_path = ROOT / "checkpoints" / "anc_model_fp32.onnx"

    visualizer = LiveANCVisualizer(
        onnx_model_path=onnx_path,
        input_dev=_parse_dev(args.input),
        output_dev=_parse_dev(args.output),
        min_gain=args.min_gain,
    )
    visualizer.start()


if __name__ == "__main__":
    main()
