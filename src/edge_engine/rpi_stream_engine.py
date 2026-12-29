import queue
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import scipy.io.wavfile as wav
from scipy.signal import resample

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.metrics import calculate_pesq, calculate_snr, calculate_stoi

SAMPLE_RATE = 16000
N_FFT = 320
HOP_LEN = 160
NUM_FREQ_BINS = 161


def _to_float32_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if np.issubdtype(audio.dtype, np.floating):
        return audio.astype(np.float32)
    if audio.dtype == np.uint8:
        return (audio.astype(np.float32) - 128.0) / 128.0
    return audio.astype(np.float32) / float(np.iinfo(audio.dtype).max + 1)


class RPiStreamEngine:
    """Frame-by-frame ONNX streaming engine using STFT overlap-add."""

    def __init__(
        self,
        onnx_model_path: str | Path,
        context_frames: int = 8,
        min_gain: float = 0.02,
        lookahead: int = 1,
        bypass: bool = False,
    ):
        self.onnx_model_path = str(onnx_model_path)
        self.lookahead = max(0, lookahead)
        self.context_frames = max(context_frames, self.lookahead + 2)
        self.min_gain = min_gain
        self.bypass = bypass

        # Periodic Hann window satisfies COLA at 50% overlap
        n = np.arange(N_FFT)
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT)).astype(np.float32)

        self.input_buffer = np.zeros(N_FFT, dtype=np.float32)
        self.output_buffer = np.zeros(N_FFT, dtype=np.float32)
        self.spec_context = np.zeros((1, 1, self.context_frames, NUM_FREQ_BINS), dtype=np.float32)
        self.phase_history = [np.zeros(NUM_FREQ_BINS, dtype=np.float32) for _ in range(self.context_frames)]
        self.raw_mag_history = [np.zeros(NUM_FREQ_BINS, dtype=np.float32) for _ in range(self.context_frames)]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(self.onnx_model_path, opts, providers=["CPUExecutionProvider"])
        print(f"Loaded ONNX model: {Path(self.onnx_model_path).name}")

        self.latencies: list[float] = []
        self.vad_state = 0.0
        self.prev_mask = np.zeros(NUM_FREQ_BINS, dtype=np.float32)
        self.spec_kernel = np.array([0.15, 0.70, 0.15], dtype=np.float32)

    def reset(self):
        self.input_buffer.fill(0)
        self.output_buffer.fill(0)
        self.spec_context.fill(0)
        self.phase_history = [np.zeros(NUM_FREQ_BINS, dtype=np.float32) for _ in range(self.context_frames)]
        self.raw_mag_history = [np.zeros(NUM_FREQ_BINS, dtype=np.float32) for _ in range(self.context_frames)]
        self.vad_state = 0.0
        self.prev_mask.fill(0.0)
        self.latencies.clear()

    def process_frame(self, in_samples: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()

        if len(in_samples) < HOP_LEN:
            in_samples = np.pad(in_samples, (0, HOP_LEN - len(in_samples)))
        else:
            in_samples = in_samples[:HOP_LEN]

        if self.bypass:
            return in_samples.copy()

        self.input_buffer[:-HOP_LEN] = self.input_buffer[HOP_LEN:]
        self.input_buffer[-HOP_LEN:] = in_samples

        stft_frame = np.fft.rfft(self.input_buffer * self.window)
        mag = np.abs(stft_frame).reshape(1, 1, 1, NUM_FREQ_BINS).astype(np.float32)
        phase = np.angle(stft_frame).astype(np.float32)

        self.spec_context[:, :, :-1, :] = self.spec_context[:, :, 1:, :]
        self.spec_context[:, :, -1:, :] = mag
        self.phase_history.pop(0)
        self.phase_history.append(phase)
        self.raw_mag_history.pop(0)
        self.raw_mag_history.append(mag.flatten())

        target_idx = -(1 + self.lookahead)
        target_raw_mag = self.raw_mag_history[target_idx]

        ort_out = self.session.run(None, {"noisy_spec": self.spec_context})
        enhanced_mag = ort_out[0][0, 0, target_idx, :].flatten()

        raw_mask = np.clip(enhanced_mag / (target_raw_mag + 1e-8), 0.0, 1.0)
        peak_voice = float(np.max(raw_mask))
        mean_energy = float(np.mean(target_raw_mag))

        # Suppress sudden broadband bursts that have low speech confidence
        if (mean_energy > 0.03) and (peak_voice < 0.05):
            self.vad_state = 0.0
            self.prev_mask.fill(0.0)
        elif peak_voice > 0.12:
            self.vad_state = max(self.vad_state * 0.85, peak_voice)
        else:
            self.vad_state *= 0.70

        voice_weight = float(np.clip((self.vad_state - 0.06) / 0.14, 0.0, 1.0))
        soft_power = 1.0 - 0.30 * voice_weight

        # Keep a small floor across the speech band (~150 Hz - 3.8 kHz)
        vocal_floor = np.full(NUM_FREQ_BINS, 0.005, dtype=np.float32)
        vocal_floor[3:77] = 0.005 + 0.085 * voice_weight
        curr_mask = np.maximum(raw_mask ** soft_power, vocal_floor)

        curr_mask = np.convolve(curr_mask, self.spec_kernel, mode="same")
        smoothed_mask = 0.40 * self.prev_mask + 0.60 * curr_mask
        self.prev_mask = smoothed_mask.copy()

        if self.min_gain > 0:
            smoothed_mask = np.maximum(smoothed_mask, self.min_gain)

        enhanced_mag = target_raw_mag * smoothed_mask
        gain = 1.0 + 0.35 * voice_weight

        enhanced_stft = enhanced_mag * np.exp(1j * self.phase_history[target_idx])
        enhanced_time_frame = np.fft.irfft(enhanced_stft).astype(np.float32)

        self.output_buffer[:-HOP_LEN] = self.output_buffer[HOP_LEN:]
        self.output_buffer[-HOP_LEN:] = 0.0
        self.output_buffer += enhanced_time_frame

        out_samples = np.clip(self.output_buffer[:HOP_LEN].copy() * gain, -1.0, 1.0)
        self.latencies.append((time.perf_counter() - t0) * 1000.0)
        return out_samples

    def process_file(self, input_wav_path: str | Path, output_wav_path: str | Path) -> dict:
        self.reset()
        sr, raw_audio = wav.read(input_wav_path)
        audio_data = _to_float32_mono(raw_audio)
        if sr != SAMPLE_RATE:
            target_len = int(len(audio_data) * SAMPLE_RATE / sr)
            audio_data = resample(audio_data, target_len).astype(np.float32)

        num_samples = len(audio_data)
        out_audio = np.zeros(num_samples, dtype=np.float32)

        for idx in range(0, num_samples, HOP_LEN):
            chunk = audio_data[idx : idx + HOP_LEN]
            if len(chunk) < HOP_LEN:
                break
            out_audio[idx : idx + HOP_LEN] = self.process_frame(chunk)

        max_val = np.max(np.abs(out_audio)) + 1e-8
        if max_val > 1.0:
            out_audio /= max_val

        out_path = Path(output_wav_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wav.write(out_path, SAMPLE_RATE, (out_audio * 32767).astype(np.int16))

        return {
            "processed_samples": num_samples,
            "duration_sec": num_samples / SAMPLE_RATE,
            "avg_latency_ms": float(np.mean(self.latencies)) if self.latencies else 0.0,
            "p99_latency_ms": float(np.percentile(self.latencies, 99)) if self.latencies else 0.0,
            "lookahead_hops": self.lookahead,
            "output_path": str(out_path),
        }

    @staticmethod
    def list_audio_devices():
        import sounddevice as sd

        devices = sd.query_devices()
        print("\nAudio devices:")
        for idx, dev in enumerate(devices):
            caps = []
            if dev["max_input_channels"] > 0:
                caps.append(f"in:{dev['max_input_channels']}ch")
            if dev["max_output_channels"] > 0:
                caps.append(f"out:{dev['max_output_channels']}ch")
            tag = " [default]" if idx in (sd.default.device[0], sd.default.device[1]) else ""
            print(f"  [{idx}] {dev['name']} ({', '.join(caps)}){tag}")
        print()
        return devices

    def start_live_stream(self, duration_sec: float | None = None, input_device=None, output_device=None):
        import sounddevice as sd

        in_idx = sd.default.device[0] if input_device in (None, "default", "pulse") else input_device
        out_idx = sd.default.device[1] if output_device in (None, "default", "pulse") else output_device
        in_channels = max(1, min(2, sd.query_devices(in_idx, "input")["max_input_channels"]))
        out_channels = max(1, min(2, sd.query_devices(out_idx, "output")["max_output_channels"]))

        audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
        input_fifo = np.zeros(0, dtype=np.float32)
        output_fifo = np.zeros(0, dtype=np.float32)
        self.reset()

        def input_callback(indata, frames, time_info, status):
            nonlocal input_fifo
            in_mono = np.mean(indata, axis=1).astype(np.float32) if indata.shape[1] > 1 else indata[:, 0].astype(np.float32)
            input_fifo = np.concatenate([input_fifo, in_mono])
            while len(input_fifo) >= HOP_LEN:
                chunk = input_fifo[:HOP_LEN]
                input_fifo = input_fifo[HOP_LEN:]
                try:
                    audio_queue.put_nowait(self.process_frame(chunk))
                except queue.Full:
                    pass

        def output_callback(outdata, frames, time_info, status):
            nonlocal output_fifo
            while len(output_fifo) < frames:
                try:
                    output_fifo = np.concatenate([output_fifo, audio_queue.get_nowait()])
                except queue.Empty:
                    break

            if len(output_fifo) >= frames:
                send_data = output_fifo[:frames]
                output_fifo = output_fifo[frames:]
            else:
                send_data = np.pad(output_fifo, (0, frames - len(output_fifo)))
                output_fifo = np.zeros(0, dtype=np.float32)

            for ch in range(outdata.shape[1]):
                outdata[:, ch] = send_data

        in_dev = None if input_device in (None, "default", "pulse") else input_device
        out_dev = None if output_device in (None, "default", "pulse") else output_device

        print(f"Live stream started (sr={SAMPLE_RATE}, hop={HOP_LEN}, in={in_dev}, out={out_dev})")
        in_stream = sd.InputStream(samplerate=SAMPLE_RATE, device=in_dev, channels=in_channels, callback=input_callback)
        out_stream = sd.OutputStream(samplerate=SAMPLE_RATE, device=out_dev, channels=out_channels, callback=output_callback)

        with in_stream, out_stream:
            if duration_sec is None:
                print("Press Ctrl+C to stop.")
                try:
                    while True:
                        time.sleep(0.5)
                except KeyboardInterrupt:
                    print("\nStopped.")
            else:
                sd.sleep(int(duration_sec * 1000))

        avg_lat = float(np.mean(self.latencies)) if self.latencies else 0.0
        print(f"Avg frame latency: {avg_lat:.2f} ms")


if __name__ == "__main__":
    onnx_path = ROOT / "checkpoints" / "anc_model_int8.onnx"
    if not onnx_path.exists():
        onnx_path = ROOT / "checkpoints" / "anc_model_fp32.onnx"
    if not onnx_path.exists():
        from src.export.export_onnx import export_to_onnx_and_quantize

        _, onnx_path_str = export_to_onnx_and_quantize(ROOT)
        onnx_path = Path(onnx_path_str)

    engine = RPiStreamEngine(onnx_model_path=onnx_path)
    val_files = sorted((ROOT / "data" / "val_synthetic").glob("noisy_*.wav"))

    if not val_files:
        print("No WAVs in data/val_synthetic/. Run dataset_generator.py first.")
    else:
        test_file = val_files[0]
        output_file = ROOT / "data" / "val_synthetic" / "enhanced_output_test.wav"
        results = engine.process_file(test_file, output_file)
        print(
            f"{test_file.name} ({results['duration_sec']:.2f}s) | "
            f"avg={results['avg_latency_ms']:.2f}ms p99={results['p99_latency_ms']:.2f}ms"
        )

        clean_file = test_file.with_name(test_file.name.replace("noisy_", "clean_", 1))
        if clean_file.exists():
            _, c_data = wav.read(clean_file)
            _, n_data = wav.read(test_file)
            _, e_data = wav.read(output_file)

            delay = (1 + engine.lookahead) * HOP_LEN
            n = min(len(c_data), len(e_data)) - delay
            c_al, n_al, e_al = c_data[:n], n_data[:n], e_data[delay : delay + n]
            raw_snr = calculate_snr(c_al, n_al)
            enh_snr = calculate_snr(c_al, e_al)
            print(
                f"SNR {raw_snr:.2f} -> {enh_snr:.2f} dB ({enh_snr - raw_snr:+.2f} dB) | "
                f"STOI {calculate_stoi(c_al, e_al):.4f} | PESQ {calculate_pesq(c_al, e_al):.4f}"
            )
