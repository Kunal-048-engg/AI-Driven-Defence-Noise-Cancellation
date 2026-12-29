# Real-Time Noise Cancellation for Tactical Comms

Low-latency speech denoising built with PyTorch and ONNX Runtime, tested on PC and Raspberry Pi 4.

It includes two streaming options:
- A custom lightweight CRN model (`src/models/model.py`, ~733k params) trained on synthetic speech + noise pairs (engine, gunfire, radio static).
- A two-stage DTLN ONNX pipeline (`src/edge_engine/dtln_stream_engine.py`) for live audio input on Linux/PipeWire setups.

## Project layout

```text
AI_ANC_Defence_System/
├── checkpoints/
│   ├── best_anc_model.pt        # PyTorch CRN checkpoint
│   ├── anc_model_fp32.onnx      # Exported FP32 model
│   ├── anc_model_int8.onnx      # Dynamic INT8 quantized model
│   └── dtln/
│       ├── dtln_1.onnx          # DTLN stage 1 (STFT mask)
│       └── dtln_2.onnx          # DTLN stage 2 (time-domain refinement)
├── src/
│   ├── dashboard/
│   │   ├── app.py               # Streamlit demo app
│   │   └── live_visualizer.py   # Live matplotlib waveform/spectrum monitor
│   ├── data_engine/
│   │   └── dataset_generator.py # Synthetic speech/noise mixer (-10 to +15 dB)
│   ├── edge_engine/
│   │   ├── dtln_stream_engine.py   # DTLN real-time engine (PipeWire optional)
│   │   ├── rpi_stream_engine.py    # CRN ONNX overlap-add engine
│   │   └── live_hardware_stream.py # CLI wrapper for live mic/output streaming
│   ├── export/
│   │   └── export_onnx.py       # PyTorch -> ONNX FP32 -> INT8 quantization
│   ├── models/
│   │   └── model.py             # LightweightCRN definition
│   ├── training/
│   │   └── train.py             # Training loop (SI-SNR + multi-res STFT loss)
│   └── utils/
│       └── metrics.py           # SNR, STOI, PESQ, SI-SNR, STFT loss
├── requirements.txt
└── .gitignore
```

`data/` is generated locally and ignored by git.

## Setup

```bash
python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# Linux / macOS
# source venv/bin/activate

pip install -r requirements.txt
```

## Usage

### Generate synthetic data and train the CRN model

```bash
python src/data_engine/dataset_generator.py
python src/training/train.py --epochs 15 --batch-size 4
python src/export/export_onnx.py
```

### Quick offline test (CRN)

```bash
python src/edge_engine/rpi_stream_engine.py
```

### Streamlit demo

```bash
streamlit run src/dashboard/app.py
```

### Live audio streaming

List audio devices:

```bash
python src/edge_engine/live_hardware_stream.py --list-devices
```

Stream through the CRN model:

```bash
python src/edge_engine/live_hardware_stream.py --input <in_id> --output <out_id>
```

Use `--bypass` to compare against raw passthrough. For the live waveform/spectrum view:

```bash
python src/dashboard/live_visualizer.py --input <in_id> --output <out_id>
```

## Running on Raspberry Pi 4

Install PortAudio and the runtime packages:

```bash
sudo apt-get update && sudo apt-get install -y libportaudio2 pipewire-audio-client-libraries python3-pip
pip3 install sounddevice onnxruntime numpy scipy
```

Run the DTLN stream engine (pass `--no-pipewire` if you don't need automatic Bluetooth-to-ALSA link management):

```bash
python3 src/edge_engine/dtln_stream_engine.py --input 1 --output 0
```

You can override the PipeWire port prefixes with `--bluez-prefix` and `--sink-prefix` if your device names differ from the defaults (`bluez_input.` and `alsa_output.`).

## Audio / model settings

| Setting | Value |
| --- | --- |
| Sample rate | 16 kHz |
| CRN FFT / hop | 320 / 160 samples (20 ms / 10 ms) |
| CRN freq bins | 161 |
| CRN parameters | 732,673 |
| Quantization | Dynamic UINT8 via ONNX Runtime |
| DTLN block / shift | 512 / 128 samples (32 ms / 8 ms) |

## Notes

- `pystoi` and `pesq` are optional at runtime; if they are missing (or a clip is silent), `src/utils/metrics.py` returns `NaN` rather than estimating fake scores.
- `train.py` uses synthetic harmonic speech for pipeline testing. Swap in real speech/noise corpora under `data/` before expecting strong real-world generalization.
