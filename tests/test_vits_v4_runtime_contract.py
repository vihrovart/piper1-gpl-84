import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _source(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_onnx_export_has_explicit_v4_runtime_inputs():
    source = _source("src/piper/train/export_onnx.py")
    tree = ast.parse(source)
    literals = {
        value.value
        for node in ast.walk(tree)
        if isinstance(node, (ast.List, ast.Tuple))
        for value in node.elts
        if isinstance(value, ast.Constant) and isinstance(value.value, str)
    }
    assert {
        "stress_ids",
        "word_position_ids",
        "sdp_ratio",
        "duration_overrides",
    } <= literals
    assert "use_text_features=true" in source
    assert "dual_duration_predictor=true" in source


def test_torch_inference_uses_single_v4_compiler_and_runtime_ratio():
    source = _source("src/piper/train/infer_torch.py")
    assert "compile_v4_text" in source
    assert "IPAPhonemizerV4" not in source
    assert "compile_logical_units" not in source
    assert "stress_ids=stress_ids" in source
    assert "word_position_ids=word_position_ids" in source
    assert "sdp_ratio=args.sdp_ratio" in source
    assert "unicodedata.normalize" not in source
    assert "phonemes_to_ids(" not in source


def test_model_allows_tensor_ratio_for_onnx_without_float_cast_validation():
    source = _source("src/piper/train/vits/models.py")
    assert "if not torch.is_tensor(sdp_ratio)" in source
    assert "logw_sdp * sdp_ratio + logw_det * (1.0 - sdp_ratio)" in source


def test_lightning_forward_exposes_runtime_ratio():
    source = _source("src/piper/train/vits/lightning.py")
    assert "sdp_ratio=None" in source
    assert "runtime_sdp_ratio" in source
    assert "sdp_ratio=runtime_sdp_ratio" in source
