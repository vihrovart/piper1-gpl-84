import torch
import pytest
import inspect

from piper.train.vits.models import SynthesizerTrn


def test_synthesizer_forward_accepts_external_hard_alignment():
    assert "hard_alignment" in inspect.signature(SynthesizerTrn.forward).parameters


def _model(*, dual: bool = True, vits11_mode: str = "legacy") -> SynthesizerTrn:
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
        dual_duration_predictor=dual,
        vits11_mode=vits11_mode,
        width_blanks=2,
    )


def test_dual_duration_keeps_historical_sdp_namespace():
    model = _model()
    keys = model.state_dict().keys()
    assert any(key.startswith("dp.") for key in keys)
    assert any(key.startswith("dp_det.") for key in keys)
    assert not any(key.startswith("sdp.") for key in keys)


def test_sdp_ratio_selects_and_blends_log_duration(monkeypatch):
    model = _model()
    model.eval()
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    lengths = torch.tensor([3], dtype=torch.long)

    # Avoid depending on stochastic predictor internals: exercise the exact
    # blend contract at infer() by replacing the prediction helper.
    def fake_predictions(encoded, mask, g=None, *, noise_scale_w=0.8):
        shape = (encoded.size(0), 1, encoded.size(2))
        return torch.full(shape, 2.0), torch.full(shape, 0.0)

    monkeypatch.setattr(model, "duration_log_predictions", fake_predictions)

    captured = []
    commons = __import__(
        "piper.train.vits.commons", fromlist=["generate_path"]
    )
    original_generate_path = commons.generate_path

    def capture_path(duration, mask):
        captured.append(duration.detach().clone())
        return original_generate_path(duration, mask)

    monkeypatch.setattr(commons, "generate_path", capture_path)

    torch.manual_seed(1)
    model.infer(x, lengths, noise_scale=0.0, sdp_ratio=0.0)
    dp_frames = captured[-1]
    torch.manual_seed(1)
    model.infer(x, lengths, noise_scale=0.0, sdp_ratio=1.0)
    sdp_frames = captured[-1]
    torch.manual_seed(1)
    model.infer(x, lengths, noise_scale=0.0, sdp_ratio=0.5)
    blend_frames = captured[-1]

    assert torch.all(dp_frames == 1)       # ceil(exp(0))
    assert torch.all(sdp_frames == 8)      # ceil(exp(2))
    assert torch.all(blend_frames == 3)    # ceil(exp(1))


def test_sdp_ratio_range_is_validated():
    model = _model()
    x = torch.tensor([[1, 2]], dtype=torch.long)
    lengths = torch.tensor([2], dtype=torch.long)
    with pytest.raises(ValueError, match="sdp_ratio"):
        model.infer(x, lengths, sdp_ratio=1.1)


def test_dual_duration_requires_sdp():
    with pytest.raises(ValueError, match="requires use_sdp"):
        SynthesizerTrn(
            n_vocab=16,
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
            use_sdp=False,
            dual_duration_predictor=True,
        )


@pytest.mark.parametrize("vits11_mode", ["legacy", "fpn"])
def test_forward_uses_external_hard_alignment_without_calling_mas(monkeypatch, vits11_mode):
    model = _model(dual=True, vits11_mode=vits11_mode).eval()
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    x_lengths = torch.tensor([3], dtype=torch.long)
    y = torch.randn(1, 5, 6)
    y_lengths = torch.tensor([6], dtype=torch.long)
    durations = [1, 3, 2]
    hard = torch.zeros(1, 1, 6, 3)
    offset = 0
    for index, duration in enumerate(durations):
        hard[0, 0, offset : offset + duration, index] = 1
        offset += duration

    import piper.train.vits.monotonic_align as monotonic_align

    def forbidden_mas(*_args, **_kwargs):
        raise AssertionError("MAS must not run when a hard alignment teacher is supplied")

    monkeypatch.setattr(monotonic_align, "maximum_path", forbidden_mas)
    with torch.no_grad():
        _audio, _loss, attn, *_rest = model(
            x, x_lengths, y, y_lengths, hard_alignment=hard
        )
    assert torch.equal(attn, hard)
    assert attn.sum(2)[0, 0].long().tolist() == durations


def test_fpn_mode_adds_only_detachable_frame_prior_parameters():
    legacy = _model(vits11_mode="legacy")
    fpn = _model(vits11_mode="fpn")
    assert legacy.frame_prior is None
    assert fpn.frame_prior is not None
    fpn_only = {
        key for key in fpn.state_dict() if key.startswith("frame_prior.")
    }
    assert fpn_only
    assert not {key for key in legacy.state_dict() if key.startswith("frame_prior.")}


def test_fpn_prior_is_frame_level_after_teacher_expansion():
    model = _model(vits11_mode="fpn").eval()
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    x_lengths = torch.tensor([3], dtype=torch.long)
    with torch.no_grad():
        hidden, token_m, token_logs, _x_mask = model.enc_p(x, x_lengths)
    hard = torch.zeros(1, 1, 6, 3)
    hard[0, 0, 0:1, 0] = 1
    hard[0, 0, 1:4, 1] = 1
    hard[0, 0, 4:6, 2] = 1
    frame_mask = torch.ones(1, 1, 6)
    with torch.no_grad():
        frame_m, frame_logs = model.expand_prior(
            hidden, token_m, token_logs, hard, frame_mask
        )
    assert frame_m.shape == (1, model.inter_channels, 6)
    assert frame_logs.shape == (1, model.inter_channels, 6)


def test_cp_mode_forces_real_inference_blank_width():
    model = _model(vits11_mode="cp").eval()
    predicted = torch.tensor([[[5.0, 9.0, 4.0, 7.0, 3.0]]])
    ids = torch.tensor([[1, 0, 14, 0, 2]])
    actual = model.apply_duration_contract(predicted, ids)
    assert actual.tolist() == [[[5.0, 2.0, 4.0, 2.0, 3.0]]]


def test_runtime_duration_overrides_replace_post_dp_frames(monkeypatch):
    model = _model(vits11_mode="fpn").eval()
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    lengths = torch.tensor([3], dtype=torch.long)

    def fake_predictions(encoded, mask, g=None, *, noise_scale_w=0.8):
        shape = (encoded.size(0), 1, encoded.size(2))
        return torch.zeros(shape), torch.zeros(shape)

    monkeypatch.setattr(model, "duration_log_predictions", fake_predictions)

    captured = []
    commons = __import__("piper.train.vits.commons", fromlist=["generate_path"])
    original_generate_path = commons.generate_path

    def capture_path(duration, mask):
        captured.append(duration.detach().clone())
        return original_generate_path(duration, mask)

    monkeypatch.setattr(commons, "generate_path", capture_path)
    overrides = torch.tensor([[[0.0, 5.0, 0.0]]])

    with torch.no_grad():
        model.infer(
            x,
            lengths,
            noise_scale=0.0,
            sdp_ratio=0.0,
            duration_overrides=overrides,
        )

    assert captured[-1].tolist() == [[[1.0, 5.0, 1.0]]]
