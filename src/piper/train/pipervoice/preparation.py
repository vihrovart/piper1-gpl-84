"""Deterministic cache preparation shared by piperVoice manifest splits."""

import hashlib
import itertools
import math
import unicodedata
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import torch
from pysilero_vad import SileroVoiceActivityDetector

from piper.config import PhonemeType
from piper.phoneme_ids import phonemes_to_ids
from piper.phonemize_espeak import EspeakPhonemizer
from piper.train.vits.dataset import DatasetType
from piper.train.vits.mel_processing import spectrogram_torch

VAD_SAMPLE_RATE = 16000
_WORKER_VAD: Optional[SileroVoiceActivityDetector] = None
_WORKER_PHONEMIZER: Optional[EspeakPhonemizer] = None


def stable_cache_id(utterance_id: str, text: str, speaker_id: int | None) -> str:
    """Return a cache key independent of manifest order and split placement."""
    digest = hashlib.sha256()
    for value in (utterance_id, text, "" if speaker_id is None else str(speaker_id)):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def initialize_worker() -> None:
    """Create CPU-only reusable preprocessing dependencies in a worker process."""
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    global _WORKER_VAD
    _WORKER_VAD = SileroVoiceActivityDetector()


def _trim_silence(
    original: np.ndarray,
    audio_16khz: np.ndarray,
    vad: SileroVoiceActivityDetector,
    before_seconds: float,
    after_seconds: float,
) -> np.ndarray:
    """Keep the detected speech span plus configured leading and trailing audio."""
    vad.reset()
    samples_per_chunk = vad.chunk_samples()
    seconds_per_chunk = samples_per_chunk / VAD_SAMPLE_RATE
    first_chunk = None
    last_chunk = None
    for chunk_index in range(len(audio_16khz) // samples_per_chunk):
        start = chunk_index * samples_per_chunk
        chunk = audio_16khz[start : start + samples_per_chunk]
        if len(chunk) == samples_per_chunk and vad.process_array(chunk) >= 0.2:
            if first_chunk is None:
                first_chunk = chunk_index
            last_chunk = chunk_index
    if first_chunk is None or last_chunk is None:
        return original

    duration = len(audio_16khz) / VAD_SAMPLE_RATE
    first_seconds = max(0.0, first_chunk * seconds_per_chunk - before_seconds)
    last_seconds = min(duration, (last_chunk + 1) * seconds_per_chunk + after_seconds)
    first_sample = int(math.floor(len(original) * first_seconds / duration))
    last_sample = int(math.ceil(len(original) * last_seconds / duration))
    return original[first_sample:last_sample]


def process_utterance(args: tuple) -> bool:
    """Prepare one manifest row and return false when its audio is missing."""
    (
        cache_dir,
        audio_dir,
        dataset_type,
        espeak_voice,
        sample_rate,
        trim_silence,
        before_seconds,
        after_seconds,
        filter_length,
        hop_length,
        win_length,
        phoneme_id_map,
        row,
        speaker_id,
        phoneme_type,
        vowel_clusters,
    ) = args
    utterance_id = row[0]
    audio_path = audio_dir / utterance_id
    if not audio_path.exists():
        audio_path = audio_dir / f"{utterance_id}.wav"
    if not audio_path.exists():
        return False
    text = row[-2] if dataset_type == DatasetType.PHONEME_IDS else row[-1]
    cache_id = stable_cache_id(utterance_id, text, speaker_id)
    required_paths = (
        cache_dir / f"{cache_id}.phonemes.pt",
        cache_dir / f"{cache_id}.audio.pt",
        cache_dir / f"{cache_id}.spec.pt",
    )
    if all(path.exists() for path in required_paths):
        return True
    text_path = cache_dir / f"{cache_id}.txt"
    text_path.write_text(text, encoding="utf-8")

    phoneme_ids_path = cache_dir / f"{cache_id}.phonemes.pt"
    if dataset_type == DatasetType.PHONEME_IDS:
        phoneme_ids = [int(value) for value in row[-1].split()]
    else:
        if phoneme_type == PhonemeType.TEXT:
            phonemes = [list(unicodedata.normalize("NFD", text))]
        elif phoneme_type == PhonemeType.PINYIN:
            from piper.phonemize_chinese import ChinesePhonemizer

            phonemes = ChinesePhonemizer(model_dir=Path.cwd() / "local" / "g2pW").phonemize(text)
        elif phoneme_type == PhonemeType.HEBREW:
            from piper.phonemize_hebrew import HebrewPhonemizer

            phonemes = HebrewPhonemizer().phonemize(text)
        else:
            global _WORKER_PHONEMIZER
            phonemizer = _WORKER_PHONEMIZER
            if phonemizer is None:
                phonemizer = EspeakPhonemizer()
                _WORKER_PHONEMIZER = phonemizer
            phonemes = phonemizer.phonemize(
                espeak_voice, text, vowel_clusters=vowel_clusters
            )
        phoneme_ids = list(
            itertools.chain(
                *(phonemes_to_ids(sentence, id_map=phoneme_id_map) for sentence in phonemes)
            )
        )
        (cache_dir / f"{cache_id}.phonemes.txt").write_text(
            "\n".join("".join(sentence) for sentence in phonemes), encoding="utf-8"
        )
    torch.save(torch.LongTensor(phoneme_ids), phoneme_ids_path)

    audio_path_cache = cache_dir / f"{cache_id}.audio.pt"
    audio, source_rate = librosa.load(path=audio_path, sr=sample_rate, mono=True)
    if trim_silence:
        audio_16khz = (
            audio
            if source_rate == VAD_SAMPLE_RATE
            else librosa.load(path=audio_path, sr=VAD_SAMPLE_RATE, mono=True)[0]
        )
        vad = _WORKER_VAD if _WORKER_VAD is not None else SileroVoiceActivityDetector()
        audio = _trim_silence(audio, audio_16khz, vad, before_seconds, after_seconds)
    audio_tensor = torch.FloatTensor(audio)
    torch.save(audio_tensor, audio_path_cache)
    torch.save(
        spectrogram_torch(
            audio_tensor.unsqueeze(0),
            filter_length,
            sample_rate,
            hop_length,
            win_length,
            center=False,
        ).squeeze(0),
        cache_dir / f"{cache_id}.spec.pt",
    )
    return True
