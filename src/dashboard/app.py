import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io.wavfile as wav
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_engine.dataset_generator import generate_defence_noise, generate_synthetic_speech, mix_speech_and_noise
from src.edge_engine.rpi_stream_engine import HOP_LEN, RPiStreamEngine
from src.utils.metrics import calculate_pesq, calculate_snr, calculate_stoi

st.set_page_config(page_title="ANC Defence System", layout="wide")


@st.cache_data(show_spinner=False)
def create_demo_pair(scenario: str, target_snr: float, seed: int = 42):
    noise_map = {
        "Diesel Engine": "engine",
        "Gunfire Bursts": "gunfire",
        "Radio Static": "static",
    }
    np.random.seed(seed)
    speech = generate_synthetic_speech(duration_sec=3.0)
    noise = generate_defence_noise(noise_type=noise_map.get(scenario, "engine"), duration_sec=3.0)
    noisy, clean = mix_speech_and_noise(speech, noise, target_snr_db=target_snr)

    out_dir = ROOT / "data" / "val_synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    noisy_path = out_dir / "demo_noisy.wav"
    clean_path = out_dir / "demo_clean.wav"
    wav.write(noisy_path, 16000, (noisy * 32767).astype(np.int16))
    wav.write(clean_path, 16000, (clean * 32767).astype(np.int16))
    return noisy_path, noisy, clean


def _fmt_metric(val: float, digits: int) -> str:
    return "N/A" if np.isnan(val) else f"{val:.{digits}f}"


def main():
    st.title("Adaptive Noise Cancellation Demo")
    st.caption("ONNX Runtime streaming testbench (16 kHz, 10 ms hop)")

    st.sidebar.header("Controls")
    scenario = st.sidebar.selectbox("Noise environment", ["Diesel Engine", "Gunfire Bursts", "Radio Static"])
    input_snr = st.sidebar.slider("Input SNR (dB)", min_value=-10.0, max_value=15.0, value=-2.0, step=1.0)
    precision = st.sidebar.radio("Model precision", ["INT8 (quantized)", "FP32"])

    if "seed" not in st.session_state:
        st.session_state.seed = 42
    if st.sidebar.button("Regenerate sample"):
        st.session_state.seed = int(np.random.randint(1, 100000))

    model_name = "anc_model_int8.onnx" if precision.startswith("INT8") else "anc_model_fp32.onnx"
    onnx_file = ROOT / "checkpoints" / model_name
    if not onnx_file.exists():
        fallback = ROOT / "checkpoints" / "anc_model_fp32.onnx"
        if not fallback.exists():
            st.error("No ONNX model found in checkpoints/. Run src/export/export_onnx.py first.")
            return
        onnx_file = fallback

    noisy_path, noisy_audio, clean_audio = create_demo_pair(scenario, input_snr, seed=st.session_state.seed)
    enhanced_path = ROOT / "data" / "val_synthetic" / "demo_enhanced.wav"

    engine = RPiStreamEngine(onnx_model_path=onnx_file, lookahead=1)
    results = engine.process_file(noisy_path, enhanced_path)

    _, enhanced_audio = wav.read(enhanced_path)
    enhanced_audio = enhanced_audio.astype(np.float32) / 32768.0

    # Align algorithmic streaming delay: (1 + lookahead) hops
    delay = (1 + 1) * HOP_LEN
    n = min(len(clean_audio), len(enhanced_audio)) - delay
    c_eval, n_eval, e_eval = clean_audio[:n], noisy_audio[:n], enhanced_audio[delay : delay + n]

    raw_snr = calculate_snr(c_eval, n_eval)
    enh_snr = calculate_snr(c_eval, e_eval)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg frame latency", f"{results['avg_latency_ms']:.2f} ms")
    c2.metric("SNR gain", f"{enh_snr - raw_snr:+.2f} dB", f"{raw_snr:.1f} -> {enh_snr:.1f} dB")
    c3.metric("STOI", _fmt_metric(calculate_stoi(c_eval, e_eval), 3))
    c4.metric("PESQ", _fmt_metric(calculate_pesq(c_eval, e_eval), 2))

    st.divider()
    st.subheader("Audio comparison")
    a1, a2 = st.columns(2)
    with a1:
        st.caption("Noisy input")
        st.audio(noisy_path.read_bytes(), format="audio/wav")
    with a2:
        st.caption("Filtered output")
        st.audio(enhanced_path.read_bytes(), format="audio/wav")

    st.subheader("Waveforms")
    fig_wave, (ax_w1, ax_w2) = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
    t_axis = np.linspace(0, len(noisy_audio) / 16000.0, len(noisy_audio))
    ax_w1.plot(t_axis, noisy_audio, color="#d9534f", linewidth=0.8)
    ax_w1.set_title("Noisy input")
    ax_w1.grid(True, alpha=0.3)
    ax_w2.plot(t_axis, enhanced_audio, color="#2e8b57", linewidth=0.8)
    ax_w2.set_title("Filtered output")
    ax_w2.set_xlabel("Time (s)")
    ax_w2.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_wave)
    plt.close(fig_wave)

    st.subheader("Spectrograms")
    n_fft, hop_len = 320, 160
    window = np.hanning(n_fft)
    frames_noisy = np.lib.stride_tricks.sliding_window_view(np.pad(noisy_audio, (0, n_fft)), n_fft)[::hop_len] * window
    frames_enh = np.lib.stride_tricks.sliding_window_view(np.pad(enhanced_audio, (0, n_fft)), n_fft)[::hop_len] * window
    spec_noisy = np.abs(np.fft.rfft(frames_noisy, axis=1)).T
    spec_enh = np.abs(np.fft.rfft(frames_enh, axis=1)).T

    fig_spec, (ax_s1, ax_s2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax_s1.imshow(np.log10(spec_noisy + 1e-4), aspect="auto", origin="lower", cmap="inferno")
    ax_s1.set_title("Noisy input")
    ax_s1.set_ylabel("Frequency bin")
    ax_s2.imshow(np.log10(spec_enh + 1e-4), aspect="auto", origin="lower", cmap="inferno")
    ax_s2.set_title("Filtered output")
    ax_s2.set_xlabel("Frame (10 ms hop)")
    ax_s2.set_ylabel("Frequency bin")
    plt.tight_layout()
    st.pyplot(fig_spec)
    plt.close(fig_spec)


if __name__ == "__main__":
    main()
