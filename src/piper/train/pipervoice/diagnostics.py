"""Rank-zero WAV diagnostics for piperVoice VITS training."""

import json
import logging
import wave
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .latent_noise_sweeps import write_latent_noise_sweeps

_LOGGER = logging.getLogger(__name__)
_DIAGNOSTIC_SEEDS = (84, 85, 86)
_DURATION_DIAGNOSTIC_SEED = 84
_DURATION_DIAGNOSTIC_NOISE_SCALE_W = 0.8


@contextmanager
def _fixed_rng(model, seed: int):
    """Run a diagnostic sample without changing the training RNG state."""
    devices = []
    if model.device.type == "cuda":
        devices = [model.device.index or 0]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        yield


def normalize_audio(audio: torch.Tensor) -> torch.Tensor:
    """Peak-normalize a waveform for listening without changing its timing."""
    peak = float(audio.abs().max())
    return audio if peak <= 0 else audio * (1.0 / max(0.01, peak))


def save_wav(audio: torch.Tensor, path: Path, sample_rate: int) -> None:
    """Write a single-channel signed 16-bit PCM WAV diagnostic artifact."""
    samples = audio.squeeze().detach().cpu().float().numpy()
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def _log_audio(model, tag: str, audio: torch.Tensor) -> None:
    """Write a diagnostic waveform to TensorBoard when its logger supports audio."""
    logger = getattr(model, "logger", None)
    experiment = getattr(logger, "experiment", None)
    if experiment is None or not hasattr(experiment, "add_audio"):
        return
    experiment.add_audio(
        tag,
        normalize_audio(audio),
        sample_rate=model.hparams.sample_rate,
        global_step=model.global_step,
    )


def _safe_name(value: str) -> str:
    """Return a filename-safe diagnostic label."""
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)[:64]




def _duration_frames_from_logw(logw: torch.Tensor, mask: torch.Tensor, *, length_scale: float = 1.0) -> torch.Tensor:
    """Convert log-duration predictions to the exact frame counts used by VITS inference."""
    frames = torch.ceil(torch.exp(logw) * mask * length_scale).long()
    return frames.squeeze(0).squeeze(0).detach().cpu()


def _duration_ms(frames: torch.Tensor, *, hop_length: int, sample_rate: int) -> list[float]:
    """Convert duration frames to milliseconds using the model hop size."""
    frame_ms = 1000.0 * float(hop_length) / float(sample_rate)
    return [round(float(value) * frame_ms, 4) for value in frames.tolist()]


def _space1_durations(
    durations: torch.LongTensor, symbols: list[str] | tuple[str, ...] | None
) -> torch.LongTensor:
    """Force only ordinary V4 space tokens to one acoustic frame.

    The phoneme ID ``0`` is also used by non-space structural states in some
    V4 maps, so diagnostics deliberately use the compiled token symbol rather
    than the numeric ID to avoid changing their timing.
    """
    if symbols is None:
        raise ValueError("space-one diagnostics require unambiguous V4 symbols")
    if durations.ndim != 3 or durations.size(0) != 1 or durations.size(1) != 1:
        raise ValueError("durations must have shape [1, 1, text_positions]")
    if len(symbols) != durations.size(2):
        raise ValueError("symbols must match duration text positions")
    forced = durations.clone()
    for index, symbol in enumerate(symbols):
        if symbol == " ":
            forced[0, 0, index] = 1
    return forced


def _predicted_durations(
    model,
    phonemes: torch.Tensor,
    phoneme_lengths: torch.Tensor,
    *,
    speaker_id: torch.Tensor | None,
    stress_ids: torch.Tensor | None,
    word_position_ids: torch.Tensor | None,
    noise_scale_w: float,
) -> torch.LongTensor:
    """Compute the exact duration path selected by regular VITS inference."""
    speaker_embedding = (
        model.model_g.emb_g(speaker_id).unsqueeze(-1)
        if model.model_g.n_speakers > 1
        else None
    )
    x, _m_p, _logs_p, x_mask = model.model_g.enc_p(
        phonemes,
        phoneme_lengths,
        stress_ids=stress_ids,
        word_position_ids=word_position_ids,
    )
    logw_sdp, logw_det = model.model_g.duration_log_predictions(
        x, x_mask, g=speaker_embedding, noise_scale_w=noise_scale_w
    )
    sdp_ratio = float(getattr(model.hparams, "sdp_ratio", 0.0))
    logw = logw_sdp if logw_det is None else (
        logw_sdp * sdp_ratio + logw_det * (1.0 - sdp_ratio)
    )
    durations = torch.ceil(torch.exp(logw) * x_mask)
    return model.model_g.apply_duration_contract(durations, phonemes).long()


def _oracle_durations(oracle_attn: torch.Tensor) -> torch.LongTensor:
    """Extract exact per-token frames from an MFA/MAS hard alignment."""
    if oracle_attn.ndim != 4 or oracle_attn.size(1) != 1:
        raise ValueError("oracle_attn must have shape [batch, 1, frames, tokens]")
    return oracle_attn.sum(dim=2).round().to(dtype=torch.long)


def _infer_diagnostic(
    model,
    phonemes: torch.Tensor,
    phoneme_lengths: torch.Tensor,
    *,
    speaker_id: torch.Tensor | None,
    stress_ids: torch.Tensor | None,
    word_position_ids: torch.Tensor | None,
    noise_scale: float,
    noise_scale_w: float,
    force_durations: torch.LongTensor,
) -> torch.Tensor:
    """Run one diagnostic inference path with fixed token durations."""
    audio, _attn, _mask, _latent = model.model_g.infer(
        phonemes,
        phoneme_lengths,
        sid=speaker_id,
        noise_scale=noise_scale,
        length_scale=1.0,
        noise_scale_w=noise_scale_w,
        stress_ids=stress_ids,
        word_position_ids=word_position_ids,
        force_durations=force_durations,
    )
    return audio


def _cumulative_boundaries(frames: torch.Tensor) -> list[int]:
    """Return cumulative frame boundaries including the zero origin."""
    values = [0]
    total = 0
    for value in frames.tolist():
        total += int(value)
        values.append(total)
    return values


def _duration_trace(
    model,
    phonemes: torch.Tensor,
    phoneme_lengths: torch.Tensor,
    *,
    speaker_id: torch.Tensor | None = None,
    stress_ids: torch.Tensor | None = None,
    word_position_ids: torch.Tensor | None = None,
    oracle_attn: torch.Tensor | None = None,
    teacher_source: str = "mas",
    mas_shadow_attn: torch.Tensor | None = None,
    symbols: list[str] | tuple[str, ...] | None = None,
    sdp_ratio: float | None = None,
) -> dict:
    """Build teacher/MAS-shadow/SDP/DP duration traces for one utterance."""
    speaker_embedding = (
        model.model_g.emb_g(speaker_id).unsqueeze(-1)
        if model.model_g.n_speakers > 1
        else None
    )
    with torch.inference_mode():
        x, _m_p, _logs_p, x_mask = model.model_g.enc_p(
            phonemes,
            phoneme_lengths,
            stress_ids=stress_ids,
            word_position_ids=word_position_ids,
        )
        with _fixed_rng(model, _DURATION_DIAGNOSTIC_SEED):
            logw_sdp, logw_det = model.model_g.duration_log_predictions(
                x,
                x_mask,
                g=speaker_embedding,
                noise_scale_w=_DURATION_DIAGNOSTIC_NOISE_SCALE_W,
            )

    if sdp_ratio is None:
        sdp_ratio = float(getattr(model.hparams, "sdp_ratio", 0.0))
    if not 0.0 <= float(sdp_ratio) <= 1.0:
        raise ValueError("sdp_ratio must be in [0, 1]")

    sdp_frames = _duration_frames_from_logw(logw_sdp, x_mask)
    if logw_det is None:
        det_frames = None
        blend_frames = sdp_frames.clone()
    else:
        det_frames = _duration_frames_from_logw(logw_det, x_mask)
        blend_logw = (
            logw_sdp * float(sdp_ratio)
            + logw_det * (1.0 - float(sdp_ratio))
        )
        blend_frames = _duration_frames_from_logw(blend_logw, x_mask)
    blend_frames = (
        model.model_g.apply_duration_contract(
            blend_frames.to(model.device).view(1, 1, -1), phonemes
        )
        .squeeze(0)
        .squeeze(0)
        .detach()
        .cpu()
        .long()
    )

    teacher_frames = None
    if oracle_attn is not None:
        teacher_frames = (
            oracle_attn.sum(dim=2)
            .squeeze(0)
            .squeeze(0)
            .detach()
            .cpu()
            .round()
            .to(torch.int64)
        )

    mas_frames = None
    if mas_shadow_attn is not None:
        mas_frames = (
            mas_shadow_attn.sum(dim=2)
            .squeeze(0)
            .squeeze(0)
            .detach()
            .cpu()
            .round()
            .to(torch.int64)
        )
    elif teacher_frames is not None and teacher_source == "mas":
        mas_frames = teacher_frames.clone()

    hop_length = int(model.hparams.hop_length)
    sample_rate = int(model.hparams.sample_rate)

    def pack(frames: torch.Tensor | None):
        if frames is None:
            return None
        return {
            "frames": [int(value) for value in frames.tolist()],
            "milliseconds": _duration_ms(
                frames, hop_length=hop_length, sample_rate=sample_rate
            ),
            "cumulative_frames": _cumulative_boundaries(frames),
            "total_frames": int(frames.sum().item()),
        }

    phone_values = [int(value) for value in phonemes.squeeze(0).detach().cpu().tolist()]
    stress_values = (
        [int(value) for value in stress_ids.squeeze(0).detach().cpu().tolist()]
        if stress_ids is not None
        else None
    )
    word_position_values = (
        [int(value) for value in word_position_ids.squeeze(0).detach().cpu().tolist()]
        if word_position_ids is not None
        else None
    )
    if symbols is not None and len(symbols) != len(phone_values):
        raise ValueError("symbols must have the same length as phoneme_ids")

    packed_sdp = pack(sdp_frames)
    packed_det = pack(det_frames)
    packed_blend = pack(blend_frames)
    packed_teacher = pack(teacher_frames)
    packed_mas = pack(mas_frames)

    stress_names = {0: "NONE", 1: "PRIMARY"}
    word_position_names = {0: "NONE", 1: "SINGLE", 2: "BEGIN", 3: "MIDDLE", 4: "END"}
    tokens = []
    for index, phone_id in enumerate(phone_values):
        token = {
            "index": index,
            "symbol": symbols[index] if symbols is not None else None,
            "phoneme_id": phone_id,
            "stress_id": stress_values[index] if stress_values is not None else None,
            "stress": (
                stress_names.get(stress_values[index], str(stress_values[index]))
                if stress_values is not None
                else None
            ),
            "word_position_id": (
                word_position_values[index] if word_position_values is not None else None
            ),
            "word_position": (
                word_position_names.get(
                    word_position_values[index], str(word_position_values[index])
                )
                if word_position_values is not None
                else None
            ),
            "teacher_frames": (packed_teacher["frames"][index] if packed_teacher is not None else None),
            "mas_frames": (packed_mas["frames"][index] if packed_mas is not None else None),
            "sdp_frames": packed_sdp["frames"][index],
            "dp_frames": (packed_det["frames"][index] if packed_det is not None else None),
            "blend_frames": packed_blend["frames"][index],
        }
        tokens.append(token)

    return {
        "phoneme_ids": phone_values,
        "symbols": list(symbols) if symbols is not None else None,
        "stress_ids": stress_values,
        "word_position_ids": word_position_values,
        "tokens": tokens,
        "frame_ms": 1000.0 * float(hop_length) / float(sample_rate),
        "sdp": packed_sdp,
        "deterministic_dp": packed_det,
        "blend": packed_blend,
        "teacher_source": teacher_source if packed_teacher is not None else None,
        "teacher": packed_teacher,
        "mas": packed_mas,
        "settings": {
            "sdp_seed": _DURATION_DIAGNOSTIC_SEED,
            "sdp_noise_scale_w": _DURATION_DIAGNOSTIC_NOISE_SCALE_W,
            "sdp_ratio": float(sdp_ratio),
            "length_scale": 1.0,
        },
    }


def _write_duration_json(path: Path, *, text: str | None, trace: dict) -> None:
    """Persist one human-inspectable duration trace."""
    payload = {"text": text, **trace}
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _reverse_symbols(model, phonemes: torch.Tensor) -> list[str] | None:
    """Resolve one human-readable symbol for every direct phoneme ID when possible."""
    config = getattr(getattr(model.trainer, "datamodule", None), "piper_config", None)
    id_map = getattr(config, "phoneme_id_map", None) if config is not None else None
    if not isinstance(id_map, dict):
        return None
    reverse: dict[int, str] = {}
    ambiguous: set[int] = set()
    for symbol, ids in id_map.items():
        values = ids if isinstance(ids, list) else [ids]
        if len(values) != 1:
            continue
        value = int(values[0])
        if value in reverse and reverse[value] != symbol:
            ambiguous.add(value)
        else:
            reverse[value] = str(symbol)
    values = [int(value) for value in phonemes.squeeze(0).detach().cpu().tolist()]
    if any(value in ambiguous or value not in reverse for value in values):
        return None
    return [reverse[value] for value in values]


def _probe_inputs(model, text: str):
    """Compile a text probe through the same public V4 entry point as training/runtime."""
    config = getattr(getattr(model.trainer, "datamodule", None), "piper_config", None)
    if config is None:
        return None
    if not getattr(model.model_g, "use_text_features", False):
        raise RuntimeError("probe diagnostics require the V4 text-feature model contract")

    try:
        from src.phonemizer.sequence_compiler import compile_v4_text

        compiled = compile_v4_text(
            text,
            require_stress=False,
            id_map=config.phoneme_id_map,
            intersperse_blank=bool(getattr(config, "intersperse_blank", True)),
        )
        return {
            "phoneme_ids": list(compiled.phone_ids),
            "stress_ids": list(compiled.stress_ids),
            "word_position_ids": list(compiled.word_position_ids),
            "symbols": list(compiled.symbols),
        }
    except Exception as exc:
        _LOGGER.warning("[probe] V4 compilation failed for %r: %s", text, exc)
        return None


def _write_test_audio(model, epoch_dir: Path) -> None:
    """Write regular and H/I/J text-inference WAVs for fixed test utterances."""
    for index, utterance in enumerate(model.trainer.datamodule.test_dataset):
        text = utterance.phoneme_ids.unsqueeze(0).to(model.device)
        lengths = torch.LongTensor([len(utterance.phoneme_ids)]).to(model.device)
        speaker_id = utterance.speaker_id.to(model.device) if utterance.speaker_id is not None else None
        stress_ids = (
            utterance.stress_ids.unsqueeze(0).to(model.device)
            if utterance.stress_ids is not None
            else None
        )
        word_position_ids = (
            utterance.word_position_ids.unsqueeze(0).to(model.device)
            if utterance.word_position_ids is not None
            else None
        )
        with torch.inference_mode():
            audio = model(
                text,
                lengths,
                [0.667, 1.0, 0.8],
                sid=speaker_id,
                stress_ids=stress_ids,
                word_position_ids=word_position_ids,
            )
            symbols = _reverse_symbols(model, text)
            zero_space1 = _space1_durations(
                _predicted_durations(
                    model,
                    text,
                    lengths,
                    speaker_id=speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    noise_scale_w=0.0,
                ),
                symbols,
            )
            default_space1 = _space1_durations(
                _predicted_durations(
                    model,
                    text,
                    lengths,
                    speaker_id=speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    noise_scale_w=0.8,
                ),
                symbols,
            )
            h_audio = _infer_diagnostic(
                model,
                text,
                lengths,
                speaker_id=speaker_id,
                stress_ids=stress_ids,
                word_position_ids=word_position_ids,
                noise_scale=0.0,
                noise_scale_w=0.0,
                force_durations=zero_space1,
            )
            with _fixed_rng(model, _DIAGNOSTIC_SEEDS[0]):
                i_audio = _infer_diagnostic(
                    model,
                    text,
                    lengths,
                    speaker_id=speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    noise_scale=0.667,
                    noise_scale_w=0.8,
                    force_durations=default_space1,
                )

            cached_teacher_attn = (
                utterance.hard_alignment.unsqueeze(0).unsqueeze(0).to(model.device)
                if utterance.hard_alignment is not None
                else None
            )
            if cached_teacher_attn is None:
                raise RuntimeError("J_oracle_default requires cached external MFA alignment")
            j_durations = _oracle_durations(cached_teacher_attn)
            with _fixed_rng(model, _DIAGNOSTIC_SEEDS[0]):
                j_audio = _infer_diagnostic(
                    model,
                    text,
                    lengths,
                    speaker_id=speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    noise_scale=0.667,
                    noise_scale_w=0.8,
                    force_durations=j_durations,
                )
        stem = f"{index}_{_safe_name(utterance.text or str(index))}"
        save_wav(normalize_audio(audio), epoch_dir / f"{stem}.wav", model.hparams.sample_rate)
        save_wav(normalize_audio(h_audio), epoch_dir / f"{stem}_H_space1_zero.wav", model.hparams.sample_rate)
        save_wav(normalize_audio(i_audio), epoch_dir / f"{stem}_I_space1_default.wav", model.hparams.sample_rate)
        save_wav(normalize_audio(j_audio), epoch_dir / f"{stem}_J_oracle_default.wav", model.hparams.sample_rate)


def _write_probes(model, epoch: int, epoch_dir: Path) -> None:
    """Generate configured textual probe WAVs for one completed epoch."""
    probe_path = model._probe_phrases_path
    if (
        probe_path is None
        or not probe_path.exists()
        or model.hparams.probe_every_n_epochs <= 0
        or epoch % model.hparams.probe_every_n_epochs
    ):
        return
    try:
        probes = json.loads(probe_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _LOGGER.warning("[probe] Cannot read %s: %s", probe_path, exc)
        return
    if not isinstance(probes, dict):
        return
    probe_dir = epoch_dir / "probe"
    probe_dir.mkdir(exist_ok=True)
    for name, text in probes.items():
        if not isinstance(name, str) or not isinstance(text, str) or not text.strip():
            continue
        compiled = _probe_inputs(model, text.strip())
        if not compiled or not compiled["phoneme_ids"]:
            continue
        ids = torch.LongTensor(compiled["phoneme_ids"]).unsqueeze(0).to(model.device)
        lengths = torch.LongTensor([ids.size(1)]).to(model.device)
        stress_ids = (
            torch.LongTensor(compiled["stress_ids"]).unsqueeze(0).to(model.device)
            if compiled["stress_ids"] is not None
            else None
        )
        word_position_ids = (
            torch.LongTensor(compiled["word_position_ids"]).unsqueeze(0).to(model.device)
            if compiled["word_position_ids"] is not None
            else None
        )
        with torch.inference_mode():
            audio = model(
                ids,
                lengths,
                [0.667, 1.0, 0.8],
                stress_ids=stress_ids,
                word_position_ids=word_position_ids,
            )
        safe_name = _safe_name(name)
        save_wav(normalize_audio(audio), probe_dir / f"{safe_name}.wav", model.hparams.sample_rate)
        trace = _duration_trace(
            model,
            ids,
            lengths,
            stress_ids=stress_ids,
            word_position_ids=word_position_ids,
            symbols=compiled["symbols"],
        )
        _write_duration_json(
            probe_dir / f"{safe_name}.duration.json",
            text=text.strip(),
            trace=trace,
        )
        _log_audio(model, f"probe/{safe_name}", audio)


def _write_reconstructions(model, epoch: int, epoch_dir: Path) -> None:
    """Write deterministic A-J VITS path diagnostics for held-out utterances."""
    if not model.hparams.posterior_reconstruction_test:
        return
    if epoch % model.hparams.posterior_reconstruction_every_n_epochs:
        return
    # CIFS can report FileExistsError for a stale directory after a container
    # restart at the same epoch. Global step makes a diagnostic attempt unique.
    output_dir = epoch_dir / f"diagnostics-step-{model.global_step:08d}"
    output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for index, utterance in enumerate(model.trainer.datamodule.test_dataset):
        phonemes = utterance.phoneme_ids.unsqueeze(0).to(model.device)
        phoneme_lengths = torch.LongTensor([len(utterance.phoneme_ids)]).to(model.device)
        spectrogram = utterance.spectrogram.unsqueeze(0).to(model.device)
        spectrogram_lengths = torch.LongTensor([utterance.spectrogram.size(1)]).to(model.device)
        speaker_id = utterance.speaker_id.to(model.device) if utterance.speaker_id is not None else None
        stress_ids = (
            utterance.stress_ids.unsqueeze(0).to(model.device)
            if utterance.stress_ids is not None
            else None
        )
        word_position_ids = (
            utterance.word_position_ids.unsqueeze(0).to(model.device)
            if utterance.word_position_ids is not None
            else None
        )
        cached_teacher_attn = (
            utterance.hard_alignment.unsqueeze(0).unsqueeze(0).to(model.device)
            if utterance.hard_alignment is not None
            else None
        )
        teacher_source = "mfa" if cached_teacher_attn is not None else "mas"
        speaker_embedding = model.model_g.emb_g(speaker_id).unsqueeze(-1) if model.model_g.n_speakers > 1 else None
        with torch.inference_mode():
            # B: posterior sample with a fixed seed. C and D reuse that exact z.
            with _fixed_rng(model, _DIAGNOSTIC_SEEDS[0]):
                z, m_q, logs_q, mask = model.model_g.enc_q(
                    spectrogram, spectrogram_lengths, g=speaker_embedding
                )
            posterior_audio = model.model_g.dec(z * mask, g=speaker_embedding)
            posterior_mean_audio = model.model_g.dec(m_q * mask, g=speaker_embedding)

            # D: an identity test for the learned normalizing flow.
            z_p = model.model_g.flow(z, mask, g=speaker_embedding)
            z_round_trip = model.model_g.flow(z_p, mask, g=speaker_embedding, reverse=True)
            flow_round_trip_audio = model.model_g.dec(z_round_trip * mask, g=speaker_embedding)

            # E: use the actual training teacher. In external-MFA mode this is
            # the cached hard alignment; otherwise it is standard VITS MAS.
            with _fixed_rng(model, _DIAGNOSTIC_SEEDS[0]):
                _unused, _loss, oracle_attn, _slice, _x_mask, oracle_mask, _latent = model.model_g(
                    phonemes,
                    phoneme_lengths,
                    spectrogram,
                    spectrogram_lengths,
                    speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    hard_alignment=cached_teacher_attn,
                )

            # Keep MAS as a shadow diagnostic when MFA is the teacher. Resetting
            # the same seed makes the posterior sample identical, so differences
            # here are alignment-source differences rather than RNG differences.
            mas_shadow_attn = None
            if cached_teacher_attn is not None:
                with _fixed_rng(model, _DIAGNOSTIC_SEEDS[0]):
                    _u, _l, mas_shadow_attn, _s, _xm, _ym, _lat = model.model_g(
                        phonemes,
                        phoneme_lengths,
                        spectrogram,
                        spectrogram_lengths,
                        speaker_id,
                        stress_ids=stress_ids,
                        word_position_ids=word_position_ids,
                        hard_alignment=None,
                    )
            prior_hidden, prior_mean, prior_logs, _prior_mask = model.model_g.enc_p(
                phonemes,
                phoneme_lengths,
                stress_ids=stress_ids,
                word_position_ids=word_position_ids,
            )
            oracle_prior_mean, oracle_prior_logs = model.model_g.expand_prior(
                prior_hidden,
                prior_mean,
                prior_logs,
                oracle_attn,
                oracle_mask,
            )
            oracle_z = model.model_g.flow(
                oracle_prior_mean, oracle_mask, g=speaker_embedding, reverse=True
            )
            oracle_duration_audio = model.model_g.dec(oracle_z * oracle_mask, g=speaker_embedding)

            # F: deterministic text inference. G: ordinary inference across fixed seeds.
            full_zero_audio, predicted_attn, _predicted_mask, _latent = model.model_g.infer(
                phonemes,
                phoneme_lengths,
                sid=speaker_id,
                noise_scale=0.0,
                length_scale=1.0,
                noise_scale_w=0.0,
                stress_ids=stress_ids,
                word_position_ids=word_position_ids,
            )
            default_audios = {}
            for seed in _DIAGNOSTIC_SEEDS:
                with _fixed_rng(model, seed):
                    default_audio, _attn, _mask, _latent = model.model_g.infer(
                        phonemes,
                        phoneme_lengths,
                        sid=speaker_id,
                        noise_scale=0.667,
                        length_scale=1.0,
                        noise_scale_w=0.8,
                        stress_ids=stress_ids,
                        word_position_ids=word_position_ids,
                    )
                default_audios[f"G_full_default_seed_{seed}"] = default_audio
            symbols = _reverse_symbols(model, phonemes)
            zero_space1 = _space1_durations(
                _predicted_durations(
                    model,
                    phonemes,
                    phoneme_lengths,
                    speaker_id=speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    noise_scale_w=0.0,
                ),
                symbols,
            )
            default_space1 = _space1_durations(
                _predicted_durations(
                    model,
                    phonemes,
                    phoneme_lengths,
                    speaker_id=speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    noise_scale_w=0.8,
                ),
                symbols,
            )
            h_space1_zero_audio = _infer_diagnostic(
                model,
                phonemes,
                phoneme_lengths,
                speaker_id=speaker_id,
                stress_ids=stress_ids,
                word_position_ids=word_position_ids,
                noise_scale=0.0,
                noise_scale_w=0.0,
                force_durations=zero_space1,
            )
            with _fixed_rng(model, _DIAGNOSTIC_SEEDS[0]):
                i_space1_default_audio = _infer_diagnostic(
                    model,
                    phonemes,
                    phoneme_lengths,
                    speaker_id=speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    noise_scale=0.667,
                    noise_scale_w=0.8,
                    force_durations=default_space1,
                )
                j_oracle_default_audio = _infer_diagnostic(
                    model,
                    phonemes,
                    phoneme_lengths,
                    speaker_id=speaker_id,
                    stress_ids=stress_ids,
                    word_position_ids=word_position_ids,
                    noise_scale=0.667,
                    noise_scale_w=0.8,
                    force_durations=_oracle_durations(oracle_attn),
                )
        target_audio = utterance.audio_norm.to(model.device)
        target_length = target_audio.shape[-1]
        posterior_audio = posterior_audio[..., :target_length]
        posterior_mean_audio = posterior_mean_audio[..., :target_length]
        flow_round_trip_audio = flow_round_trip_audio[..., :target_length]
        oracle_duration_audio = oracle_duration_audio[..., :target_length]
        prefix = f"{index:02d}_{_safe_name(utterance.text or str(index))}"
        sweep_manifests = write_latent_noise_sweeps(
            model,
            output_dir,
            prefix,
            index,
            m_q,
            logs_q,
            mask,
            oracle_prior_mean,
            oracle_prior_logs,
            oracle_mask,
            speaker_embedding,
        )
        outputs = {
            "A_ground_truth": target_audio,
            "B_posterior_sample_seed_84": posterior_audio,
            "C_posterior_mean": posterior_mean_audio,
            "D_flow_round_trip": flow_round_trip_audio,
            "E_oracle_duration": oracle_duration_audio,
            "F_full_zero_noise": full_zero_audio,
            **default_audios,
            "H_space1_zero": h_space1_zero_audio,
            "I_space1_default": i_space1_default_audio,
            "J_oracle_default": j_oracle_default_audio,
        }
        files = {}
        for name, audio in outputs.items():
            filename = f"{prefix}_{name}.wav"
            save_wav(normalize_audio(audio), output_dir / filename, model.hparams.sample_rate)
            _log_audio(model, f"diagnostics/{index:02d}/{name}", audio)
            files[name] = filename
        masked_difference = (z_round_trip - z) * mask
        oracle_durations = (
            oracle_attn.sum(dim=2).squeeze(0).squeeze(0).detach().cpu().round().to(torch.int64)
        )
        predicted_durations = (
            predicted_attn.sum(dim=2).squeeze(0).squeeze(0).detach().cpu().round().to(torch.int64)
        )
        duration_error = (predicted_durations - oracle_durations).abs()
        duration_trace = _duration_trace(
            model,
            phonemes,
            phoneme_lengths,
            speaker_id=speaker_id,
            stress_ids=stress_ids,
            word_position_ids=word_position_ids,
            oracle_attn=oracle_attn,
            teacher_source=teacher_source,
            mas_shadow_attn=mas_shadow_attn,
            symbols=_reverse_symbols(model, phonemes),
        )
        duration_filename = f"{prefix}_alignment.json"
        _write_duration_json(
            output_dir / duration_filename,
            text=utterance.text,
            trace=duration_trace,
        )
        records.append(
            {
                "index": index,
                "text": utterance.text,
                "files": files,
                "seeds": list(_DIAGNOSTIC_SEEDS),
                "scales": {
                    "F_full_zero_noise": {"noise_scale": 0.0, "noise_scale_w": 0.0},
                    "G_full_default": {"noise_scale": 0.667, "noise_scale_w": 0.8},
                    "H_space1_zero": {
                        "noise_scale": 0.0,
                        "noise_scale_w": 0.0,
                        "space_frames": 1,
                    },
                    "I_space1_default": {
                        "noise_scale": 0.667,
                        "noise_scale_w": 0.8,
                        "space_frames": 1,
                    },
                    "J_oracle_default": {
                        "noise_scale": 0.667,
                        "noise_scale_w": 0.8,
                        "timing": teacher_source,
                    },
                },
                "flow_round_trip": {
                    "masked_mse": float(masked_difference.square().mean().item()),
                    "masked_max_abs": float(masked_difference.abs().max().item()),
                },
                "duration_trace": duration_filename,
                "teacher_source": teacher_source,
                "durations_frames": {
                    "teacher": oracle_durations.tolist(),
                    "oracle": oracle_durations.tolist(),
                    "mas_shadow": (
                        mas_shadow_attn.sum(dim=2).squeeze(0).squeeze(0).detach().cpu().round().to(torch.int64).tolist()
                        if mas_shadow_attn is not None
                        else (oracle_durations.tolist() if teacher_source == "mas" else None)
                    ),
                    "predicted": predicted_durations.tolist(),
                    "mean_abs_error": float(duration_error.float().mean().item()),
                    "max_abs_error": int(duration_error.max().item()),
                },
                "latent_noise_sweeps": sweep_manifests,
            }
        )
    (output_dir / "manifest.json").write_text(
        json.dumps({"epoch": epoch, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_epoch_diagnostics(model) -> None:
    """Write piperVoice diagnostic artifacts from global rank zero after validation."""
    if model.trainer.sanity_checking or not getattr(model.trainer, "is_global_zero", True):
        return
    if model._audio_samples_dir is None:
        return
    epoch = int(model.current_epoch)
    epoch_dir = model._audio_samples_dir / f"epoch_{epoch:04d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    _write_test_audio(model, epoch_dir)
    _write_probes(model, epoch, epoch_dir)
    _write_reconstructions(model, epoch, epoch_dir)
