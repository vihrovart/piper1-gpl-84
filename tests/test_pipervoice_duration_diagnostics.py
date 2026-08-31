import json
import math
from types import SimpleNamespace

import torch

from piper.train.pipervoice.diagnostics import (
    _duration_trace,
    _oracle_durations,
    _space1_durations,
    _write_duration_json,
    _write_reconstructions,
)
from piper.train.vits.models import SynthesizerTrn


def _model() -> SynthesizerTrn:
    return SynthesizerTrn(
        n_vocab=32,
        spec_channels=5,
        segment_size=4,
        inter_channels=8,
        hidden_channels=8,
        filter_channels=16,
        n_heads=2,
        n_layers=1,
        kernel_size=3,
        p_dropout=0.0,
        resblock="2",
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 2),),
        upsample_rates=(2,),
        upsample_initial_channel=16,
        upsample_kernel_sizes=(4,),
        n_speakers=1,
        gin_channels=0,
        use_sdp=True,
        dual_duration_predictor=True,
    ).eval()


def test_duration_trace_contains_mas_sdp_dp_blend_and_boundaries(monkeypatch):
    model_g = _model()
    wrapper = SimpleNamespace(
        model_g=model_g,
        device=torch.device("cpu"),
        hparams=SimpleNamespace(hop_length=256, sample_rate=22050, sdp_ratio=0.0),
    )
    phonemes = torch.tensor([[1, 2, 3]], dtype=torch.long)
    lengths = torch.tensor([3], dtype=torch.long)

    def fake_predictions(encoded, mask, g=None, *, noise_scale_w=0.8):
        assert noise_scale_w == 0.8
        return (
            torch.tensor([[[0.0, math.log(2.0), math.log(3.0)]]]),
            torch.zeros((1, 1, 3)),
        )

    monkeypatch.setattr(model_g, "duration_log_predictions", fake_predictions)
    oracle_attn = torch.zeros((1, 1, 6, 3))
    oracle_attn[0, 0, 0:2, 0] = 1
    oracle_attn[0, 0, 2:4, 1] = 1
    oracle_attn[0, 0, 4:6, 2] = 1

    trace = _duration_trace(
        wrapper,
        phonemes,
        lengths,
        oracle_attn=oracle_attn,
        symbols=["m", " ", "a"],
    )

    assert trace["teacher_source"] == "mas"
    assert trace["teacher"]["frames"] == [2, 2, 2]
    assert trace["mas"]["frames"] == [2, 2, 2]
    assert trace["mas"]["cumulative_frames"] == [0, 2, 4, 6]
    assert trace["sdp"]["frames"] == [1, 2, 3]
    assert trace["deterministic_dp"]["frames"] == [1, 1, 1]
    # Diagnostic default is production default: sdp_ratio=0 -> deterministic DP.
    assert trace["blend"]["frames"] == [1, 1, 1]
    assert trace["settings"]["sdp_seed"] == 84
    assert trace["settings"]["sdp_noise_scale_w"] == 0.8
    assert trace["settings"]["sdp_ratio"] == 0.0
    assert trace["symbols"] == ["m", " ", "a"]
    assert trace["tokens"][1]["symbol"] == " "
    assert trace["tokens"][1]["mas_frames"] == 2
    assert trace["tokens"][1]["dp_frames"] == 1
    assert len(trace["mas"]["milliseconds"]) == 3


def test_duration_json_keeps_unicode_and_has_no_fake_mas(tmp_path, monkeypatch):
    model_g = _model()
    wrapper = SimpleNamespace(
        model_g=model_g,
        device=torch.device("cpu"),
        hparams=SimpleNamespace(hop_length=256, sample_rate=22050, sdp_ratio=0.0),
    )
    phonemes = torch.tensor([[1, 2]], dtype=torch.long)
    lengths = torch.tensor([2], dtype=torch.long)

    def fake_predictions(encoded, mask, g=None, *, noise_scale_w=0.8):
        return torch.zeros((1, 1, 2)), torch.zeros((1, 1, 2))

    monkeypatch.setattr(model_g, "duration_log_predictions", fake_predictions)
    trace = _duration_trace(wrapper, phonemes, lengths)
    assert trace["mas"] is None

    path = tmp_path / "probe.duration.json"
    _write_duration_json(path, text="мир?", trace=trace)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["text"] == "мир?"
    assert payload["mas"] is None
    assert payload["deterministic_dp"]["frames"] == [1, 1]


def test_duration_trace_uses_model_sdp_ratio_for_blend(monkeypatch):
    model_g = _model()
    wrapper = SimpleNamespace(
        model_g=model_g,
        device=torch.device("cpu"),
        hparams=SimpleNamespace(
            hop_length=256, sample_rate=22050, sdp_ratio=0.5
        ),
    )
    phonemes = torch.tensor([[1, 2]], dtype=torch.long)
    lengths = torch.tensor([2], dtype=torch.long)

    def fake_predictions(encoded, mask, g=None, *, noise_scale_w=0.8):
        return torch.full((1, 1, 2), 2.0), torch.zeros((1, 1, 2))

    monkeypatch.setattr(model_g, "duration_log_predictions", fake_predictions)
    trace = _duration_trace(wrapper, phonemes, lengths)

    assert trace["sdp"]["frames"] == [8, 8]
    assert trace["deterministic_dp"]["frames"] == [1, 1]
    assert trace["blend"]["frames"] == [3, 3]
    assert trace["settings"]["sdp_ratio"] == 0.5


def test_duration_trace_separates_external_teacher_from_shadow_mas(monkeypatch):
    model_g = _model()
    wrapper = SimpleNamespace(
        model_g=model_g,
        device=torch.device("cpu"),
        hparams=SimpleNamespace(hop_length=256, sample_rate=22050, sdp_ratio=0.0),
    )
    phonemes = torch.tensor([[1, 2, 3]], dtype=torch.long)
    lengths = torch.tensor([3], dtype=torch.long)

    def fake_predictions(encoded, mask, g=None, *, noise_scale_w=0.8):
        return torch.zeros((1, 1, 3)), torch.zeros((1, 1, 3))

    monkeypatch.setattr(model_g, "duration_log_predictions", fake_predictions)
    teacher = torch.zeros((1, 1, 6, 3))
    teacher[0, 0, 0:1, 0] = 1
    teacher[0, 0, 1:4, 1] = 1
    teacher[0, 0, 4:6, 2] = 1
    mas = torch.zeros((1, 1, 6, 3))
    mas[0, 0, 0:2, 0] = 1
    mas[0, 0, 2:3, 1] = 1
    mas[0, 0, 3:6, 2] = 1

    trace = _duration_trace(
        wrapper,
        phonemes,
        lengths,
        oracle_attn=teacher,
        teacher_source="mfa",
        mas_shadow_attn=mas,
    )

    assert trace["teacher_source"] == "mfa"
    assert trace["teacher"]["frames"] == [1, 3, 2]
    assert trace["mas"]["frames"] == [2, 1, 3]
    assert trace["tokens"][1]["teacher_frames"] == 3
    assert trace["tokens"][1]["mas_frames"] == 1


def test_reconstructions_use_unique_global_step_directory(tmp_path):
    model = SimpleNamespace(
        current_epoch=10,
        global_step=6160,
        hparams=SimpleNamespace(
            posterior_reconstruction_test=True,
            posterior_reconstruction_every_n_epochs=10,
        ),
        trainer=SimpleNamespace(datamodule=SimpleNamespace(test_dataset=[])),
    )
    epoch_dir = tmp_path / "epoch_0010"
    (epoch_dir / "diagnostics").mkdir(parents=True)

    _write_reconstructions(model, 10, epoch_dir)

    assert (epoch_dir / "diagnostics-step-00006160" / "manifest.json").exists()


def test_space1_durations_only_changes_ordinary_space_symbols():
    durations = torch.tensor([[[5, 6, 7, 8]]], dtype=torch.long)

    forced = _space1_durations(durations, ["<bos>", " ", "_", "<eos>"])

    assert forced.tolist() == [[[5, 1, 7, 8]]]
    assert durations.tolist() == [[[5, 6, 7, 8]]]


def test_oracle_durations_extracts_full_token_frame_counts():
    oracle = torch.zeros((1, 1, 5, 3), dtype=torch.uint8)
    oracle[0, 0, 0:2, 0] = 1
    oracle[0, 0, 2:3, 1] = 1
    oracle[0, 0, 3:5, 2] = 1

    assert _oracle_durations(oracle).tolist() == [[[2, 1, 2]]]


def test_infer_accepts_exact_forced_durations():
    model_g = _model()
    phonemes = torch.tensor([[1, 2, 3]], dtype=torch.long)
    lengths = torch.tensor([3], dtype=torch.long)
    durations = torch.tensor([[[1, 2, 1]]], dtype=torch.long)

    _audio, attn, y_mask, _latent = model_g.infer(
        phonemes, lengths, noise_scale=0.0, force_durations=durations
    )

    assert y_mask.shape[2] == 4
    assert attn.sum(dim=2).long().tolist() == [[[1, 2, 1]]]
