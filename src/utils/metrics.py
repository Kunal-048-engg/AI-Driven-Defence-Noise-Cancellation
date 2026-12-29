import numpy as np

try:
    import torch
    import torch.nn as nn

    _nn_base = nn.Module
except ImportError:
    torch = None
    _nn_base = object

try:
    from pystoi import stoi as _pystoi_calc
except ImportError:
    _pystoi_calc = None

try:
    from pesq import pesq as _pesq_calc
except ImportError:
    _pesq_calc = None


def sisnr_loss(preds, targets, eps: float = 1e-8):
    if preds.dim() == 3:
        preds = preds.squeeze(1)
    if targets.dim() == 3:
        targets = targets.squeeze(1)

    preds_zm = preds - torch.mean(preds, dim=-1, keepdim=True)
    targets_zm = targets - torch.mean(targets, dim=-1, keepdim=True)

    dot = torch.sum(preds_zm * targets_zm, dim=-1, keepdim=True)
    target_energy = torch.sum(targets_zm ** 2, dim=-1, keepdim=True) + eps
    s_target = (dot / target_energy) * targets_zm
    e_noise = preds_zm - s_target

    s_energy = torch.sum(s_target ** 2, dim=-1) + eps
    n_energy = torch.sum(e_noise ** 2, dim=-1) + eps

    return -torch.mean(10.0 * torch.log10(s_energy / n_energy + eps))


class MultiResSTFTLoss(_nn_base):
    def __init__(self, fft_sizes=(512, 320, 128), hop_sizes=(256, 160, 64), win_lengths=(512, 320, 128)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def _single_stft_loss(self, x, y, n_fft: int, hop_len: int, win_len: int):
        window = torch.hann_window(win_len, device=x.device)
        x_mag = torch.abs(
            torch.stft(x, n_fft=n_fft, hop_length=hop_len, win_length=win_len, window=window, return_complex=True)
        ) + 1e-7
        y_mag = torch.abs(
            torch.stft(y, n_fft=n_fft, hop_length=hop_len, win_length=win_len, window=window, return_complex=True)
        ) + 1e-7

        sc_loss = torch.norm(y_mag - x_mag, p="fro") / (torch.norm(y_mag, p="fro") + 1e-7)
        log_mag_loss = torch.mean(torch.abs(torch.log(y_mag) - torch.log(x_mag)))
        return sc_loss + log_mag_loss

    def forward(self, preds, targets):
        if preds.dim() == 3:
            preds = preds.squeeze(1)
        if targets.dim() == 3:
            targets = targets.squeeze(1)

        total = 0.0
        for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            total = total + self._single_stft_loss(preds, targets, n_fft, hop, win)
        return total / len(self.fft_sizes)


def _align(clean: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clean = np.asarray(clean, dtype=np.float32).flatten()
    other = np.asarray(other, dtype=np.float32).flatten()
    n = min(len(clean), len(other))
    return clean[:n], other[:n]


def calculate_snr(clean: np.ndarray, noisy_or_enhanced: np.ndarray) -> float:
    clean, other = _align(clean, noisy_or_enhanced)
    noise = other - clean
    signal_power = np.mean(clean ** 2) + 1e-8
    noise_power = np.mean(noise ** 2) + 1e-8
    return float(10.0 * np.log10(signal_power / noise_power))


def calculate_stoi(clean: np.ndarray, enhanced: np.ndarray, fs: int = 16000) -> float:
    if _pystoi_calc is None:
        return float("nan")
    clean, enhanced = _align(clean, enhanced)
    return float(_pystoi_calc(clean, enhanced, fs, extended=False))


def calculate_pesq(clean: np.ndarray, enhanced: np.ndarray, fs: int = 16000) -> float:
    if _pesq_calc is None:
        return float("nan")
    clean, enhanced = _align(clean, enhanced)
    mode = "wb" if fs == 16000 else "nb"
    try:
        return float(_pesq_calc(fs, clean, enhanced, mode))
    except ValueError:
        # pesq raises ValueError on completely silent clips
        return float("nan")


if __name__ == "__main__":
    if torch is not None:
        clean_t = torch.randn(2, 16000)
        noisy_t = clean_t + torch.randn(2, 16000) * 0.3
        print(f"SI-SNR loss: {sisnr_loss(noisy_t, clean_t).item():.4f} dB")
        print(f"STFT loss:   {MultiResSTFTLoss()(noisy_t, clean_t).item():.4f}")
        clean_np, noisy_np = clean_t[0].numpy(), noisy_t[0].numpy()
    else:
        clean_np = np.random.randn(16000).astype(np.float32)
        noisy_np = clean_np + np.random.randn(16000).astype(np.float32) * 0.3

    print(f"SNR:  {calculate_snr(clean_np, noisy_np):.2f} dB")
    print(f"STOI: {calculate_stoi(clean_np, noisy_np):.4f}")
    print(f"PESQ: {calculate_pesq(clean_np, noisy_np):.4f}")
