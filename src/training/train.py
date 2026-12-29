import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_engine.dataset_generator import create_synthetic_dataset
from src.models.model import LightweightCRN
from src.utils.metrics import MultiResSTFTLoss, calculate_snr, calculate_stoi, sisnr_loss

N_FFT = 320
HOP_LEN = 160


class ANCDataset(Dataset):
    def __init__(self, data_dir: Path):
        self.pairs = []
        for n_path in sorted(data_dir.glob("noisy_*.wav")):
            c_path = data_dir / n_path.name.replace("noisy_", "clean_", 1)
            if c_path.exists():
                self.pairs.append((n_path, c_path))

        if not self.pairs:
            raise ValueError(f"No paired WAV files found in {data_dir}. Run dataset_generator.py first.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        noisy_path, clean_path = self.pairs[idx]
        _, noisy = wav.read(noisy_path)
        _, clean = wav.read(clean_path)

        noisy = noisy.astype(np.float32) / 32768.0
        clean = clean.astype(np.float32) / 32768.0
        n = min(len(noisy), len(clean))
        return torch.from_numpy(noisy[:n]), torch.from_numpy(clean[:n])


def _enhance_batch(model, noisy_wave, target_len, window):
    noisy_stft = torch.stft(
        noisy_wave, n_fft=N_FFT, hop_length=HOP_LEN, win_length=N_FFT, window=window, return_complex=True
    )
    noisy_mag = torch.abs(noisy_stft).unsqueeze(1).permute(0, 1, 3, 2)
    noisy_phase = torch.angle(noisy_stft)

    enhanced_mag = model(noisy_mag).squeeze(1).permute(0, 2, 1)
    enhanced_stft = enhanced_mag * torch.exp(1j * noisy_phase)
    return torch.istft(
        enhanced_stft, n_fft=N_FFT, hop_length=HOP_LEN, win_length=N_FFT, window=window, length=target_len
    )


def _combined_loss(stft_loss_fn, enhanced_wave, clean_wave):
    # Scale SI-SNR into roughly the same range as multi-res STFT loss
    return 0.5 * stft_loss_fn(enhanced_wave, clean_wave) + 0.5 * (sisnr_loss(enhanced_wave, clean_wave) + 30.0) / 30.0


def train_anc_model(project_root: Path, num_epochs: int = 15, batch_size: int = 4, lr: float = 1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    train_dir = project_root / "data" / "train_synthetic"
    val_dir = project_root / "data" / "val_synthetic"
    checkpoint_dir = project_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if not train_dir.exists() or not any(train_dir.glob("noisy_*.wav")):
        print("No synthetic dataset found, generating one...")
        create_synthetic_dataset(base_dir=str(project_root), num_train=30, num_val=10)

    train_loader = DataLoader(ANCDataset(train_dir), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(ANCDataset(val_dir), batch_size=batch_size, shuffle=False)

    model = LightweightCRN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    stft_loss_fn = MultiResSTFTLoss().to(device)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    window = torch.hann_window(N_FFT, device=device)

    best_val_loss = float("inf")
    best_path = checkpoint_dir / "best_anc_model.pt"

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0

        for noisy_wave, clean_wave in train_loader:
            noisy_wave = noisy_wave.to(device)
            clean_wave = clean_wave.to(device)

            enhanced_wave = _enhance_batch(model, noisy_wave, clean_wave.shape[-1], window)
            loss = _combined_loss(stft_loss_fn, enhanced_wave, clean_wave)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        snr_gains, stoi_scores = [], []

        with torch.no_grad():
            for noisy_wave, clean_wave in val_loader:
                noisy_wave = noisy_wave.to(device)
                clean_wave = clean_wave.to(device)

                enhanced_wave = _enhance_batch(model, noisy_wave, clean_wave.shape[-1], window)
                val_loss += _combined_loss(stft_loss_fn, enhanced_wave, clean_wave).item()

                c_np = clean_wave[0].cpu().numpy()
                n_np = noisy_wave[0].cpu().numpy()
                e_np = enhanced_wave[0].cpu().numpy()
                snr_gains.append(calculate_snr(c_np, e_np) - calculate_snr(c_np, n_np))
                stoi_scores.append(calculate_stoi(c_np, e_np))

        avg_val = val_loss / len(val_loader)
        avg_snr_gain = float(np.mean(snr_gains)) if snr_gains else 0.0
        avg_stoi = float(np.nanmean(stoi_scores)) if stoi_scores else float("nan")
        scheduler.step(avg_val)

        stoi_txt = f"{avg_stoi:.4f}" if not np.isnan(avg_stoi) else "n/a"
        print(
            f"Epoch {epoch:02d}/{num_epochs:02d} ({time.time() - t0:.1f}s) "
            f"train={avg_train:.4f} val={avg_val:.4f} snr_gain={avg_snr_gain:+.2f}dB stoi={stoi_txt}"
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": float(avg_val),
                    "snr_gain": avg_snr_gain,
                    "stoi": avg_stoi,
                },
                best_path,
            )
            print(f"  saved -> {best_path}")

    return best_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the LightweightCRN model")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_anc_model(project_root=ROOT, num_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
