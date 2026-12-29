import time
import torch
import torch.nn as nn


class LightweightCRN(nn.Module):
    """Lightweight Convolutional Recurrent Network for STFT magnitude masking."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()

        # Frequency downsampling: 161 -> 81 -> 41
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1))
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()

        self.flat_freq_dim = 32 * 41

        self.gru = nn.GRU(
            input_size=self.flat_freq_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, self.flat_freq_dim)

        # Frequency upsampling: 41 -> 81 -> 161
        self.deconv1 = nn.ConvTranspose2d(
            32, 16, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), output_padding=(0, 0)
        )
        self.bn3 = nn.BatchNorm2d(16)
        self.deconv2 = nn.ConvTranspose2d(
            16, 1, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), output_padding=(0, 0)
        )
        self.sigmoid = nn.Sigmoid()

    def predict_mask(self, noisy_spec: torch.Tensor) -> torch.Tensor:
        """Predicts an ideal ratio mask for input shape [B, 1, T, F]."""
        freq_bins = noisy_spec.shape[-1]

        x = self.relu(self.bn1(self.conv1(noisy_spec)))
        x = self.relu(self.bn2(self.conv2(x)))

        b_out, c_out, t_out, f_out = x.shape
        x_flat = x.permute(0, 2, 1, 3).contiguous().view(b_out, t_out, c_out * f_out)

        gru_out, _ = self.gru(x_flat)
        proj_out = self.fc(gru_out)

        x_rec = proj_out.view(b_out, t_out, c_out, f_out).permute(0, 2, 1, 3).contiguous()
        x_rec = self.relu(self.bn3(self.deconv1(x_rec)))
        mask = self.sigmoid(self.deconv2(x_rec))
        return mask[:, :, :, :freq_bins]

    def forward(self, noisy_spec: torch.Tensor) -> torch.Tensor:
        return noisy_spec * self.predict_mask(noisy_spec)


if __name__ == "__main__":
    model = LightweightCRN()
    model.eval()

    dummy_frame = torch.randn(1, 1, 1, 161).abs()
    t0 = time.perf_counter()
    with torch.no_grad():
        output = model(dummy_frame)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {num_params:,} | Single-frame CPU: {elapsed_ms:.2f} ms | Out shape: {list(output.shape)}")

    multiframe = torch.randn(1, 1, 100, 161).abs()
    with torch.no_grad():
        multi_out = model(multiframe)
    print(f"1s batch shape: {list(multi_out.shape)}")
