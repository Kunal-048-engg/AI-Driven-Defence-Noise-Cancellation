import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.edge_engine.rpi_stream_engine import RPiStreamEngine


def _parse_dev(val: str | None):
    if val is None or val.strip() == "":
        return None
    try:
        return int(val)
    except ValueError:
        return val.strip()


def main():
    parser = argparse.ArgumentParser(description="Live audio streaming CLI for the CRN ONNX model")
    parser.add_argument("--list-devices", action="store_true", help="List available audio devices and exit")
    parser.add_argument("--input", type=str, default=None, help="Input device index or name")
    parser.add_argument("--output", type=str, default=None, help="Output device index or name")
    parser.add_argument("--model", type=str, default=None, help="Path to ONNX model")
    parser.add_argument("--duration", type=float, default=None, help="Duration in seconds (default: until Ctrl+C)")
    parser.add_argument("--min-gain", type=float, default=0.02, help="Minimum mask floor")
    parser.add_argument("--bypass", action="store_true", help="Pass raw input through unfiltered for A/B testing")
    args = parser.parse_args()

    if args.list_devices:
        RPiStreamEngine.list_audio_devices()
        return

    if args.model:
        onnx_path = Path(args.model)
    else:
        onnx_path = ROOT / "checkpoints" / "anc_model_int8.onnx"
        if not onnx_path.exists():
            onnx_path = ROOT / "checkpoints" / "anc_model_fp32.onnx"

    if not onnx_path.exists():
        from src.export.export_onnx import export_to_onnx_and_quantize

        _, onnx_path_str = export_to_onnx_and_quantize(ROOT)
        onnx_path = Path(onnx_path_str)

    if args.input is None and args.output is None:
        RPiStreamEngine.list_audio_devices()
        input_dev = _parse_dev(input("Input device index/name [default]: "))
        output_dev = _parse_dev(input("Output device index/name [default]: "))
    else:
        input_dev = _parse_dev(args.input)
        output_dev = _parse_dev(args.output)

    print("Bypass mode ON" if args.bypass else f"ANC ON ({onnx_path.name})")
    engine = RPiStreamEngine(onnx_model_path=onnx_path, min_gain=args.min_gain, lookahead=1, bypass=args.bypass)
    engine.start_live_stream(duration_sec=args.duration, input_device=input_dev, output_device=output_dev)


if __name__ == "__main__":
    main()
