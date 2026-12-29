import os
import random
import numpy as np
import scipy.io.wavfile as wav

SAMPLE_RATE = 16000


def generate_synthetic_speech(duration_sec: float = 3.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesizes speech-like harmonic audio with pitch modulation and pauses."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    f0 = 160.0 + 40.0 * np.sin(2 * np.pi * 0.8 * t) + 20.0 * np.cos(2 * np.pi * 1.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sample_rate

    speech = np.sin(phase) + 0.6 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase) + 0.15 * np.sin(4 * phase)
    syllables = np.abs(np.sin(2 * np.pi * 3.5 * t)) ** 1.5
    pauses = (np.sin(2 * np.pi * 0.5 * t) > -0.4).astype(np.float32)

    clean = speech * syllables * pauses
    clean = (clean / (np.max(np.abs(clean)) + 1e-8)) * 0.8
    return clean.astype(np.float32)


def generate_defence_noise(noise_type: str = "engine", duration_sec: float = 3.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesizes 'engine', 'gunfire', or 'static' background noise."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    if noise_type == "engine":
        rumble = (
            np.sin(2 * np.pi * 45 * t)
            + 0.7 * np.sin(2 * np.pi * 90 * t)
            + 0.4 * np.sin(2 * np.pi * 135 * t)
        )
        noise = rumble + np.random.randn(num_samples) * 0.2
    elif noise_type == "gunfire":
        burst_interval = int(0.6 * sample_rate)
        noise = np.random.randn(num_samples) * 0.05
        for idx in range(0, num_samples - 4000, burst_interval):
            decay = np.exp(-np.linspace(0, 10, 3000))
            noise[idx : idx + 3000] += np.random.randn(3000) * decay * 2.5
    elif noise_type == "static":
        white = np.random.randn(num_samples)
        noise = np.convolve(white, np.ones(5) / 5.0, mode="same")
        noise += 0.2 * np.sin(2 * np.pi * 1800 * t) * (np.sin(2 * np.pi * 2 * t) > 0.8)
    else:
        noise = np.random.randn(num_samples)

    noise = (noise / (np.max(np.abs(noise)) + 1e-8)) * 0.8
    return noise.astype(np.float32)


def mix_speech_and_noise(speech: np.ndarray, noise: np.ndarray, target_snr_db: float) -> tuple[np.ndarray, np.ndarray]:
    """Mixes speech and noise at the target SNR (dB) and prevents clipping."""
    n = min(len(speech), len(noise))
    speech = speech[:n]
    noise = noise[:n]

    speech_power = np.mean(speech ** 2) + 1e-8
    noise_power = np.mean(noise ** 2) + 1e-8
    scale = np.sqrt(speech_power / (noise_power * (10.0 ** (target_snr_db / 10.0))))
    noisy = speech + scale * noise

    peak = max(np.max(np.abs(noisy)), np.max(np.abs(speech)))
    if peak > 1.0:
        noisy /= peak
        speech /= peak

    return noisy.astype(np.float32), speech.astype(np.float32)


def create_synthetic_dataset(base_dir: str, num_train: int = 50, num_val: int = 10, sample_rate: int = SAMPLE_RATE):
    """Generates raw and mixed train/val WAV files under <base_dir>/data."""
    raw_clean_dir = os.path.join(base_dir, "data", "raw_clean")
    raw_noise_dir = os.path.join(base_dir, "data", "raw_noise")
    train_dir = os.path.join(base_dir, "data", "train_synthetic")
    val_dir = os.path.join(base_dir, "data", "val_synthetic")
    for d in (raw_clean_dir, raw_noise_dir, train_dir, val_dir):
        os.makedirs(d, exist_ok=True)

    for i in range(10):
        sp = generate_synthetic_speech(duration_sec=3.0, sample_rate=sample_rate)
        wav.write(os.path.join(raw_clean_dir, f"clean_{i:02d}.wav"), sample_rate, (sp * 32767).astype(np.int16))

    noise_types = ("engine", "gunfire", "static")
    for nt in noise_types:
        ns = generate_defence_noise(noise_type=nt, duration_sec=5.0, sample_rate=sample_rate)
        wav.write(os.path.join(raw_noise_dir, f"noise_{nt}.wav"), sample_rate, (ns * 32767).astype(np.int16))

    for split_name, count in (("train_synthetic", num_train), ("val_synthetic", num_val)):
        target_dir = os.path.join(base_dir, "data", split_name)
        print(f"Generating {count} pairs in {split_name}...")
        for i in range(count):
            target_snr = random.uniform(-10.0, 15.0)
            noise_type = random.choice(noise_types)
            speech = generate_synthetic_speech(duration_sec=3.0, sample_rate=sample_rate)
            noise = generate_defence_noise(noise_type=noise_type, duration_sec=3.0, sample_rate=sample_rate)
            noisy, clean = mix_speech_and_noise(speech, noise, target_snr)

            wav.write(
                os.path.join(target_dir, f"noisy_{i:04d}_snr{target_snr:+.1f}dB.wav"),
                sample_rate,
                (noisy * 32767).astype(np.int16),
            )
            wav.write(
                os.path.join(target_dir, f"clean_{i:04d}_snr{target_snr:+.1f}dB.wav"),
                sample_rate,
                (clean * 32767).astype(np.int16),
            )

    print(f"Done. Dataset written to {os.path.join(base_dir, 'data')}")


if __name__ == "__main__":
    from pathlib import Path

    create_synthetic_dataset(base_dir=str(Path(__file__).resolve().parents[2]), num_train=30, num_val=10)
