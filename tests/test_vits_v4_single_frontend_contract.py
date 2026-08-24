from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _source(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_probe_diagnostics_use_public_v4_compiler_only():
    source = _source("src/piper/train/pipervoice/diagnostics.py")
    probe_block = source[source.index("def _probe_inputs"):source.index("def _write_test_audio")]

    assert "compile_v4_text" in probe_block
    assert "IPAPhonemizerV4" not in probe_block
    assert "compile_logical_units" not in probe_block
    assert "IPAPhonemizerV2" not in probe_block
    assert "phonemes_to_ids" not in probe_block
    assert "pinyin" not in probe_block
    assert "hebrew" not in probe_block


def test_torch_runtime_uses_public_v4_compiler_only():
    source = _source("src/piper/train/infer_torch.py")
    compiler_block = source[source.index("def _compile_v4_text"):source.index("def main")]

    assert "compile_v4_text" in compiler_block
    assert "IPAPhonemizerV4" not in compiler_block
    assert "compile_logical_units" not in compiler_block
    assert "phonemes_to_ids" not in compiler_block
