"""Rank-zero WAV diagnostics for piperVoice VITS training."""

import json
import logging
import wave
from pathlib import Path

import numpy as np
import torch

_LOGGER = logging.getLogger(__name__)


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


def _probe_ids(model, text: str) -> list[int] | None:
    """Phonemize a piperVoice probe using IPA-v2 when the project provides it."""
    config = getattr(getattr(model.trainer, "datamodule", None), "piper_config", None)
    if config is None:
        return None
    try:
        phoneme_type = getattr(config.phoneme_type, "value", config.phoneme_type)
        if phoneme_type == "pinyin":
            from piper.phonemize_chinese import ChinesePhonemizer, phonemes_to_ids

            phonemes = ChinesePhonemizer(model_dir=Path.cwd() / "local" / "g2pW").phonemize(text)
            return [phoneme_id for sentence in phonemes for phoneme_id in phonemes_to_ids(sentence)]
        if phoneme_type == "hebrew":
            from piper.phoneme_ids import phonemes_to_ids
            from piper.phonemize_hebrew import HebrewPhonemizer

            phonemes = HebrewPhonemizer().phonemize(text)
            return [
                phoneme_id
                for sentence in phonemes
                for phoneme_id in phonemes_to_ids(sentence, id_map=config.phoneme_id_map)
            ]
        from src.phonemizer.ipa_v2 import IPAPhonemizerV2
        from piper.phoneme_ids import phonemes_to_ids

        phonemes = IPAPhonemizerV2(require_stress=False).phonemize(text)
        return phonemes_to_ids(phonemes, id_map=config.phoneme_id_map)
    except Exception as exc:
        _LOGGER.warning("[probe] Phonemization failed for %r: %s", text, exc)
        return None


def _write_test_audio(model, epoch_dir: Path) -> None:
    """Write normal text-inference WAVs for the fixed test utterances."""
    for index, utterance in enumerate(model.trainer.datamodule.test_dataset):
        text = utterance.phoneme_ids.unsqueeze(0).to(model.device)
        lengths = torch.LongTensor([len(utterance.phoneme_ids)]).to(model.device)
        speaker_id = utterance.speaker_id.to(model.device) if utterance.speaker_id is not None else None
        with torch.inference_mode():
            audio = model(text, lengths, [0.667, 1.0, 0.8], sid=speaker_id)
        save_wav(normalize_audio(audio), epoch_dir / f"{index}_{_safe_name(utterance.text or str(index))}.wav", model.hparams.sample_rate)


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
        ids = _probe_ids(model, text.strip())
        if not ids:
            continue
        with torch.inference_mode():
            audio = model(
                torch.LongTensor(ids).unsqueeze(0).to(model.device),
                torch.LongTensor([len(ids)]).to(model.device),
                [0.667, 1.0, 0.8],
            )
        safe_name = _safe_name(name)
        save_wav(normalize_audio(audio), probe_dir / f"{safe_name}.wav", model.hparams.sample_rate)
        _log_audio(model, f"probe/{safe_name}", audio)


def _write_reconstructions(model, epoch: int, epoch_dir: Path) -> None:
    """Write target, posterior reconstruction, and text inference WAV triplets."""
    if not model.hparams.posterior_reconstruction_test:
        return
    if epoch % model.hparams.posterior_reconstruction_every_n_epochs:
        return
    output_dir = epoch_dir / "reconstruction"
    output_dir.mkdir(exist_ok=True)
    records = []
    for index, utterance in enumerate(model.trainer.datamodule.test_dataset):
        phonemes = utterance.phoneme_ids.unsqueeze(0).to(model.device)
        phoneme_lengths = torch.LongTensor([len(utterance.phoneme_ids)]).to(model.device)
        spectrogram = utterance.spectrogram.unsqueeze(0).to(model.device)
        spectrogram_lengths = torch.LongTensor([utterance.spectrogram.size(1)]).to(model.device)
        speaker_id = utterance.speaker_id.to(model.device) if utterance.speaker_id is not None else None
        speaker_embedding = model.model_g.emb_g(speaker_id).unsqueeze(-1) if model.model_g.n_speakers > 1 else None
        with torch.inference_mode():
            text_audio = model(phonemes, phoneme_lengths, [0.667, 1.0, 0.8], sid=speaker_id)
            z, _m_q, _logs_q, mask = model.model_g.enc_q(spectrogram, spectrogram_lengths, g=speaker_embedding)
            posterior_audio = model.model_g.dec(z * mask, g=speaker_embedding)
        target_audio = utterance.audio_norm.to(model.device)
        posterior_audio = posterior_audio[..., : target_audio.shape[-1]]
        prefix = f"{index:02d}_{_safe_name(utterance.text or str(index))}"
        outputs = {
            "ground_truth": target_audio,
            "posterior_reconstruction": posterior_audio,
            "pytorch_text_inference": text_audio,
        }
        files = {}
        for name, audio in outputs.items():
            filename = f"{prefix}_{name}.wav"
            save_wav(normalize_audio(audio), output_dir / filename, model.hparams.sample_rate)
            _log_audio(model, f"reconstruction/{index:02d}/{name}", audio)
            files[name] = filename
        records.append({"index": index, "text": utterance.text, "files": files})
    (output_dir / "manifest.json").write_text(json.dumps({"epoch": epoch, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")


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
