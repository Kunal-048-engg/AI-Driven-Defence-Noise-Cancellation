import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.model import LightweightCRN


def export_to_onnx_and_quantize(project_root: Path):
    checkpoint_dir = project_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    pt_path = checkpoint_dir / "best_anc_model.pt"
    fp32_path = checkpoint_dir / "anc_model_fp32.onnx"
    int8_path = checkpoint_dir / "anc_model_int8.onnx"

    model = LightweightCRN()
    if pt_path.exists():
        print(f"Loading {pt_path}")
        checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)
        state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state)
    else:
        print("Warning: best_anc_model.pt not found, exporting uninitialized weights.")

    model.eval()
    dummy_input = torch.randn(1, 1, 1, 161, dtype=torch.float32)

    # Legacy tracer handles GRU dynamic axes reliably on PyTorch 2.x
    torch.onnx.export(
        model,
        dummy_input,
        str(fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["noisy_spec"],
        output_names=["enhanced_spec"],
        dynamic_axes={
            "noisy_spec": {2: "time_frames"},
            "enhanced_spec": {2: "time_frames"},
        },
        dynamo=False,
    )
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"Exported FP32 ONNX: {fp32_path} ({fp32_mb:.2f} MB)")

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Quantized INT8 ONNX: {int8_path} ({int8_mb:.2f} MB, {fp32_mb / (int8_mb + 1e-6):.2f}x smaller)")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(int8_path), opts, providers=["CPUExecutionProvider"])

    dummy_np = np.random.randn(1, 1, 1, 161).astype(np.float32)
    for _ in range(10):
        session.run(None, {"noisy_spec": dummy_np})

    latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        session.run(None, {"noisy_spec": dummy_np})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    print(
        f"Benchmark ({int8_path.name}): "
        f"avg={np.mean(latencies):.3f} ms, p99={np.percentile(latencies, 99):.3f} ms per frame"
    )
    return str(fp32_path), str(int8_path)


if __name__ == "__main__":
    export_to_onnx_and_quantize(project_root=ROOT)
