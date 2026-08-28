"""Offline Montreal Forced Aligner teacher cache for piperVoice VITS training.

MFA is deliberately kept outside the model forward pass.  This module exports the
already-prepared (and, when configured, silence-trimmed) ``*.audio.pt`` tensors,
forces the exact V4 logical pronunciation through a generated dictionary, runs MFA
once at data-preparation time, and stores both the complete hard attention matrix
and its duration vector next to the existing VITS cache files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from piper.config import PiperConfig
from piper.train.vits.dataset import DatasetType

from .mfa_teacher_modes import (
    CONTROLLED_BLANK_ADAPTIVE,
    CONTROLLED_BLANK_MODE,
    LEGACY_MODE,
    FPN_MODE,
    project_controlled_blanks,
    semantic_token_indices,
    validate_controlled_blank_policy,
    validate_vits11_mode,
)
from .preparation import stable_cache_id

_LOGGER = logging.getLogger(__name__)

SCHEMA_VERSION = 2
PHONE_MAP_VERSION = 1
BOS = "^"
EOS = "$"
PAD = "_"
BOUNDARY_SYMBOLS = frozenset(
    {" ", "!", "'", "(", ")", ",", "-", ".", ":", ";", "?", "<p100>", "<p150>", "<p200>", "<p300>", "<p500>", "<p750>", "<p1000>"}
)

# V4 logical phone -> phone sequence used by the Russian MFA acoustic model.
# Composites remain ONE VITS duration owner: their 1..N MFA intervals are collapsed
# back to the original logical token after forced alignment.
V4_TO_RUSSIAN_MFA: Mapping[str, tuple[str, ...]] = {
    "a": ("a",), "b": ("b",), "d": ("d̪",), "e": ("e",), "f": ("f",),
    "g": ("ɡ",), "ɡ": ("ɡ",), "i": ("i",), "j": ("j",), "k": ("k",),
    "l": ("ɫ",), "ɫ": ("ɫ",), "m": ("m",), "n": ("n̪",), "o": ("o",),
    "p": ("p",), "r": ("r",), "s": ("s̪",), "t": ("t̪",), "u": ("u",),
    "v": ("v",), "x": ("x",), "z": ("z̪",), "ɐ": ("ɐ",), "ə": ("ə",),
    "ɨ": ("ɨ",), "ɪ": ("ɪ",), "ʂ": ("ʂ",), "ʐ": ("ʐ",), "ɕ": ("ɕ",),
    "bʲ": ("bʲ",), "vʲ": ("vʲ",), "gʲ": ("ɟ",), "dʲ": ("dʲ",),
    "zʲ": ("zʲ",), "kʲ": ("c",), "lʲ": ("ʎ",), "mʲ": ("mʲ",),
    "nʲ": ("ɲ",), "pʲ": ("pʲ",), "rʲ": ("rʲ",), "sʲ": ("sʲ",),
    "tʲ": ("tʲ",), "fʲ": ("fʲ",), "xʲ": ("ç",), "ɕː": ("ɕː",),
    "ʑː": ("ʑː",), "ts": ("t̪s̪",), "tɕ": ("tɕ",), "tʃ": ("tʂ",),
    "ʃ": ("ʂ",), "ʒ": ("ʐ",), "ʃtʃ": ("ɕː",), "dʑ": ("dʐː",),
    "dz": ("d̪z̪",),
    "ja": ("j", "a"), "jo": ("j", "o"), "ju": ("j", "u"),
    "je": ("j", "e"), "jɐ": ("j", "ɐ"), "jɪ": ("j", "ɪ"),
    "jə": ("j", "ə"),
}


class ExternalAlignmentError(ValueError):
    """One utterance cannot be converted into a trustworthy external teacher."""


@dataclass(frozen=True)
class LogicalToken:
    index: int
    symbol: str
    word_position: int
    mfa_phones: tuple[str, ...] = ()

    @property
    def is_phone(self) -> bool:
        return self.word_position != 0


@dataclass(frozen=True)
class AlignmentJob:
    cache_id: str
    text: str
    tokens: tuple[LogicalToken, ...]
    words: tuple[tuple[int, ...], ...]
    audio_path: Path
    spec_path: Path
    phoneme_ids_path: Path
    stress_ids_path: Path
    word_positions_path: Path


@dataclass(frozen=True)
class PhoneInterval:
    start: float
    end: float
    phone: str


def _reverse_single_id_map(id_map: Mapping[str, Sequence[int]]) -> dict[int, str]:
    reverse: dict[int, str] = {}
    for symbol, values in id_map.items():
        if not isinstance(values, (list, tuple)) or len(values) != 1:
            raise ExternalAlignmentError(
                f"external MFA requires one logical symbol per id, got {symbol!r}={values!r}"
            )
        value = int(values[0])
        if value in reverse and reverse[value] != symbol:
            raise ExternalAlignmentError(f"duplicate phoneme id {value}")
        reverse[value] = str(symbol)
    return reverse


def _logical_tokens(
    phoneme_ids: torch.Tensor,
    word_positions: torch.Tensor,
    id_map: Mapping[str, Sequence[int]],
) -> tuple[LogicalToken, ...]:
    if phoneme_ids.ndim != 1 or word_positions.ndim != 1:
        raise ExternalAlignmentError("V4 feature caches must be one-dimensional")
    if phoneme_ids.numel() != word_positions.numel():
        raise ExternalAlignmentError("phoneme and word-position cache lengths differ")
    reverse = _reverse_single_id_map(id_map)
    tokens: list[LogicalToken] = []
    for index, (phone_id, word_position) in enumerate(
        zip(phoneme_ids.tolist(), word_positions.tolist())
    ):
        symbol = reverse.get(int(phone_id))
        if symbol is None:
            raise ExternalAlignmentError(f"unknown V4 phoneme id: {phone_id}")
        word_position = int(word_position)
        if symbol == PAD:
            tokens.append(LogicalToken(index, symbol, word_position))
        elif word_position:
            mapped = V4_TO_RUSSIAN_MFA.get(symbol)
            if mapped is None:
                raise ExternalAlignmentError(
                    f"no verified Russian MFA mapping for logical phone {symbol!r}"
                )
            tokens.append(LogicalToken(index, symbol, word_position, mapped))
        else:
            if symbol not in BOUNDARY_SYMBOLS and symbol not in {BOS, EOS}:
                raise ExternalAlignmentError(
                    f"neutral V4 token is neither boundary nor BOS/EOS: {symbol!r}"
                )
            tokens.append(LogicalToken(index, symbol, word_position))
    if not tokens or tokens[0].symbol != BOS or tokens[-1].symbol != EOS:
        raise ExternalAlignmentError("external MFA V4 timeline must start with ^ and end with $")
    return tuple(tokens)


def _word_token_groups(tokens: Sequence[LogicalToken]) -> tuple[tuple[int, ...], ...]:
    """Reconstruct logical words from the existing word_position side stream."""
    words: list[tuple[int, ...]] = []
    current: list[int] = []
    for token in tokens:
        if token.symbol == PAD:
            continue
        pos = token.word_position
        if pos == 0:
            if current:
                raise ExternalAlignmentError(
                    f"word was not closed before boundary token {token.symbol!r}"
                )
            continue
        if pos == 1:  # SINGLE
            if current:
                raise ExternalAlignmentError("SINGLE phone encountered inside an open word")
            words.append((token.index,))
        elif pos == 2:  # BEGIN
            if current:
                raise ExternalAlignmentError("nested BEGIN word-position marker")
            current = [token.index]
        elif pos == 3:  # MIDDLE
            if not current:
                raise ExternalAlignmentError("MIDDLE without BEGIN")
            current.append(token.index)
        elif pos == 4:  # END
            if not current:
                raise ExternalAlignmentError("END without BEGIN")
            current.append(token.index)
            words.append(tuple(current))
            current = []
        else:
            raise ExternalAlignmentError(f"unsupported word_position id: {pos}")
    if current:
        raise ExternalAlignmentError("unterminated word_position sequence")
    if not words:
        raise ExternalAlignmentError("utterance has no spoken words")
    return tuple(words)


def _cache_paths(cache_dir: Path, cache_id: str) -> dict[str, Path]:
    return {
        "attn": cache_dir / f"{cache_id}.mfa_attn.pt",
        "durations": cache_dir / f"{cache_id}.mfa_durations.pt",
        "meta": cache_dir / f"{cache_id}.mfa_alignment.json",
        "invalid": cache_dir / f"{cache_id}.mfa_invalid.json",
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_fingerprint(model_path: Path) -> str:
    """Fingerprint only acoustic assets that can change phone boundaries."""
    if not model_path.is_dir():
        raise FileNotFoundError(f"MFA HF model directory does not exist: {model_path}")
    acoustic = model_path / "acoustic"
    required = ("final.mdl", "tree", "phones.txt", "meta.json")
    missing = [name for name in required if not (acoustic / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"MFA HF model is missing acoustic assets {missing!r}: {model_path}"
        )
    digest = hashlib.sha256()
    for name in required:
        path = acoustic / name
        digest.update(name.encode("utf-8"))
        digest.update(_sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def _validate_mfa_phone_inventory(model_path: Path) -> None:
    inventory = {
        line.split("\t", 1)[0].strip()
        for line in (model_path / "acoustic" / "phones.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    required = {phone for phones in V4_TO_RUSSIAN_MFA.values() for phone in phones}
    missing = sorted(required - inventory)
    if missing:
        raise RuntimeError(
            "configured Russian MFA acoustic model does not contain mapped phones: "
            + ", ".join(missing)
        )


def _sample_fingerprint(
    job: AlignmentJob,
    *,
    spec_length: int,
    model_fingerprint: str,
    sample_rate: int,
    hop_length: int,
    teacher_projection: str,
    width_blanks: int,
    controlled_blank_policy: str,
) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "phone_map_version": PHONE_MAP_VERSION,
        "tokens": [(t.symbol, t.word_position, list(t.mfa_phones)) for t in job.tokens],
        "spec_length": spec_length,
        "audio_sha256": _sha256_file(job.audio_path),
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "model_fingerprint": model_fingerprint,
        "teacher_projection": teacher_projection,
        "width_blanks": width_blanks if teacher_projection == CONTROLLED_BLANK_MODE else None,
    }
    if teacher_projection == CONTROLLED_BLANK_MODE:
        payload["controlled_blank_policy"] = controlled_blank_policy
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

def _cached_alignment_is_current(paths: Mapping[str, Path], fingerprint: str) -> bool:
    if not all(paths[name].exists() for name in ("attn", "durations", "meta")):
        return False
    try:
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return meta.get("fingerprint") == fingerprint and meta.get("schema_version") == SCHEMA_VERSION



def _cached_invalid_is_current(paths: Mapping[str, Path], fingerprint: str) -> str | None:
    if not paths["invalid"].exists():
        return None
    try:
        payload = json.loads(paths["invalid"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("fingerprint") != fingerprint or payload.get("schema_version") != SCHEMA_VERSION:
        return None
    reason = payload.get("reason")
    return str(reason) if reason else "cached external MFA alignment failure"


def _write_invalid(paths: Mapping[str, Path], *, reason: str, fingerprint: str | None = None) -> None:
    payload = {"schema_version": SCHEMA_VERSION, "reason": reason}
    if fingerprint is not None:
        payload["fingerprint"] = fingerprint
    paths["invalid"].write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

def _write_pcm16_wav(path: Path, audio: torch.Tensor, sample_rate: int) -> None:
    values = audio.detach().cpu().float().flatten().numpy()
    values = np.clip(values, -1.0, 1.0)
    pcm = np.round(values * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _make_hf_model_overlay(model_path: Path, target: Path, dictionary_rows: Sequence[str]) -> Path:
    """Create a lightweight MFA 3.4 HF-model overlay with our exact dictionary.

    Acoustic/G2P payloads are symlinked, not copied.  The dictionary is replaced
    by a tiny generated dictionary whose synthetic words encode the exact V4
    pronunciation, avoiding any independent MFA G2P decision.
    """
    if not model_path.is_dir() or not (model_path / "acoustic" / "final.mdl").exists():
        raise FileNotFoundError(
            "external MFA requires an MFA 3.4 HuggingFace model directory "
            f"containing acoustic/final.mdl: {model_path}"
        )
    target.mkdir(parents=True, exist_ok=True)
    for name in ("acoustic", "g2p"):
        source = model_path / name
        if source.exists():
            (target / name).symlink_to(source.resolve(), target_is_directory=True)
    readme = model_path / "README.md"
    if readme.exists():
        (target / "README.md").symlink_to(readme.resolve())
    dictionary_dir = target / "dictionary"
    dictionary_dir.mkdir()
    rules = model_path / "dictionary" / "rules.yaml"
    if rules.exists():
        (dictionary_dir / "rules.yaml").symlink_to(rules.resolve())
    (dictionary_dir / "russian_mfa.dict").write_text(
        "\n".join(dictionary_rows) + "\n", encoding="utf-8"
    )
    return target


def _make_job(source_cache_dir: Path, row: list[str], dataset_type: DatasetType, speaker_id: int | None, id_map: Mapping[str, Sequence[int]]) -> AlignmentJob:
    if dataset_type != DatasetType.PHONEME_FEATURES or len(row) < 5:
        raise ExternalAlignmentError("external MFA requires phoneme_features manifest rows")
    text, phoneme_ids_str, stress_ids_str, word_position_ids_str = row[-4:]
    cache_payload = "|".join(row[-4:])
    cache_id = stable_cache_id(row[0], cache_payload, speaker_id)
    paths = {
        "phonemes": source_cache_dir / f"{cache_id}.phonemes.pt",
        "audio": source_cache_dir / f"{cache_id}.audio.pt",
        "spec": source_cache_dir / f"{cache_id}.spec.pt",
        "stress": source_cache_dir / f"{cache_id}.stress.pt",
        "word": source_cache_dir / f"{cache_id}.word_positions.pt",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise ExternalAlignmentError(f"missing prepared cache file(s): {missing}")
    phoneme_ids = torch.load(paths["phonemes"], map_location="cpu").long()
    word_positions = torch.load(paths["word"], map_location="cpu").long()
    tokens = _logical_tokens(phoneme_ids, word_positions, id_map)
    words = _word_token_groups(tokens)
    # Manifest strings are also checked so stale/mismatched cache cannot be used.
    if phoneme_ids.tolist() != [int(v) for v in phoneme_ids_str.split()]:
        raise ExternalAlignmentError("prepared phoneme cache does not match manifest")
    if word_positions.tolist() != [int(v) for v in word_position_ids_str.split()]:
        raise ExternalAlignmentError("prepared word-position cache does not match manifest")
    stress = torch.load(paths["stress"], map_location="cpu").long()
    if stress.tolist() != [int(v) for v in stress_ids_str.split()]:
        raise ExternalAlignmentError("prepared stress cache does not match manifest")
    return AlignmentJob(
        cache_id=cache_id,
        text=text,
        tokens=tokens,
        words=words,
        audio_path=paths["audio"],
        spec_path=paths["spec"],
        phoneme_ids_path=paths["phonemes"],
        stress_ids_path=paths["stress"],
        word_positions_path=paths["word"],
    )


def _synthetic_words(job: AlignmentJob) -> list[tuple[str, tuple[str, ...]]]:
    words = []
    token_by_index = {token.index: token for token in job.tokens}
    for word_index, token_indices in enumerate(job.words):
        phones = tuple(
            phone
            for token_index in token_indices
            for phone in token_by_index[token_index].mfa_phones
        )
        words.append((f"u{job.cache_id[:12]}w{word_index:04d}", phones))
    return words


def _read_mfa_phone_intervals(path: Path) -> list[PhoneInterval]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tiers = payload.get("tiers")
    if not isinstance(tiers, dict) or not isinstance(tiers.get("phones"), dict):
        raise ExternalAlignmentError("MFA JSON is missing the phones tier")
    entries = tiers["phones"].get("entries")
    if not isinstance(entries, list):
        raise ExternalAlignmentError("MFA JSON phones tier has no entries")
    intervals: list[PhoneInterval] = []
    for entry in entries:
        if not isinstance(entry, list) or len(entry) < 3:
            continue
        start, end, phone = float(entry[0]), float(entry[1]), str(entry[2])
        if not phone or phone == "sil":
            continue
        intervals.append(PhoneInterval(start, end, phone))
    return intervals


def _collapse_logical_phone_intervals(job: AlignmentJob, mfa_intervals: Sequence[PhoneInterval]) -> dict[int, tuple[float, float]]:
    expected = [
        (token.index, phone)
        for token in job.tokens
        if token.is_phone
        for phone in token.mfa_phones
    ]
    actual = [(interval.phone, interval) for interval in mfa_intervals]
    if [phone for _index, phone in expected] != [phone for phone, _interval in actual]:
        raise ExternalAlignmentError(
            "MFA phone sequence differs from exact V4 pronunciation: "
            f"expected={[p for _i, p in expected]!r}, actual={[p for p, _i in actual]!r}"
        )
    grouped: dict[int, list[PhoneInterval]] = {}
    for (token_index, _expected_phone), (_actual_phone, interval) in zip(expected, actual):
        grouped.setdefault(token_index, []).append(interval)
    collapsed: dict[int, tuple[float, float]] = {}
    for token_index, intervals in grouped.items():
        for left, right in zip(intervals, intervals[1:]):
            if abs(left.end - right.start) > 0.035:
                raise ExternalAlignmentError(
                    f"composite MFA phones are not contiguous for token {token_index}"
                )
        collapsed[token_index] = (intervals[0].start, intervals[-1].end)
    return collapsed


def _desired_interfaces(tokens: Sequence[LogicalToken], phones: Mapping[int, tuple[float, float]], audio_seconds: float) -> list[float]:
    """Return desired continuous boundaries between every pair of VITS tokens."""
    if len(tokens) < 2:
        raise ExternalAlignmentError("not enough V4 tokens for alignment")

    def phone_interval(token: LogicalToken) -> tuple[float, float] | None:
        return phones.get(token.index) if token.is_phone else None

    interfaces = [0.0]
    for left, right in zip(tokens, tokens[1:]):
        left_interval = phone_interval(left)
        right_interval = phone_interval(right)
        if left.symbol == BOS and right_interval is not None:
            boundary = right_interval[0]
        elif left_interval is not None and right.symbol == EOS:
            boundary = left_interval[1]
        elif left_interval is not None and right_interval is not None:
            boundary = (left_interval[1] + right_interval[0]) / 2.0
        elif left_interval is not None and right.symbol in BOUNDARY_SYMBOLS:
            boundary = left_interval[1]
        elif left.symbol in BOUNDARY_SYMBOLS and right_interval is not None:
            boundary = right_interval[0]
        elif left.symbol in BOUNDARY_SYMBOLS and right.symbol == EOS:
            # A trailing punctuation/boundary owns the residual acoustic tail;
            # EOS is still guaranteed one VITS frame during quantization.
            boundary = audio_seconds
        else:
            raise ExternalAlignmentError(
                f"unsupported adjacent semantic tokens: {left.symbol!r}, {right.symbol!r}"
            )
        interfaces.append(float(boundary))
    interfaces.append(float(audio_seconds))
    if any(right + 1e-6 < left for left, right in zip(interfaces, interfaces[1:])):
        raise ExternalAlignmentError(f"non-monotonic MFA token interfaces: {interfaces!r}")
    return interfaces


def _quantize_interfaces(interfaces: Sequence[float], *, spec_length: int, sample_rate: int, hop_length: int) -> tuple[torch.LongTensor, torch.Tensor, list[int]]:
    """Project external timestamps onto the exact VITS spectrogram frame lattice.

    We quantize cumulative boundaries, not individual phone durations, so there is
    no rounding drift.  Every semantic text state receives at least one frame and
    the final duration sum is exactly ``spec_length``.
    """
    num_tokens = len(interfaces) - 1
    if num_tokens <= 0 or num_tokens > spec_length:
        raise ExternalAlignmentError(
            f"cannot allocate {spec_length} spectrogram frames to {num_tokens} text positions"
        )
    boundaries = [0]
    for index, seconds in enumerate(interfaces[1:-1], start=1):
        # STFT uses reflect padding of (n_fft-hop)/2 and center=False in this
        # project; frame centres are effectively (i+0.5)*hop/sample_rate.  The
        # cumulative count below therefore assigns frames whose centres precede
        # the requested external boundary.
        raw = int(np.ceil(seconds * sample_rate / hop_length - 0.5))
        lower = boundaries[-1] + 1
        remaining_tokens = num_tokens - index
        upper = spec_length - remaining_tokens
        boundaries.append(min(max(raw, lower), upper))
    boundaries.append(spec_length)
    durations = torch.LongTensor(
        [right - left for left, right in zip(boundaries, boundaries[1:])]
    )
    if torch.any(durations <= 0) or int(durations.sum().item()) != spec_length:
        raise ExternalAlignmentError("quantized external durations violate frame conservation")
    attn = torch.zeros(spec_length, num_tokens, dtype=torch.uint8)
    for token_index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        attn[start:end, token_index] = 1
    return durations, attn, boundaries


def _resolve_num_jobs(num_jobs: int | str) -> int:
    """Resolve 'auto' or explicit integer num_jobs to a concrete value.

    Auto-detection respects container CPU limits (cgroup v1/v2),
    sched_getaffinity, and falls back to os.cpu_count().
    Reserves one CPU for orchestration when more than one is available.
    """
    if isinstance(num_jobs, str) and num_jobs.strip().lower() == "auto":
        available = _detect_cpu_count()
        resolved = max(1, available - 1)
        _LOGGER.info(
            "[external_mfa] CPU auto-detection: available=%d, resolved_num_jobs=%d",
            available,
            resolved,
        )
        return resolved
    value = int(num_jobs)
    if value < 1:
        raise ValueError(f"mfa_num_jobs must be 'auto' or >= 1, got {value}")
    return value


def _detect_cpu_count() -> int:
    """Detect available CPUs respecting container limits."""
    import os

    # 1. sched_getaffinity (respects container CPU pinning)
    try:
        affinity = os.sched_getaffinity(0)
        if affinity:
            return len(affinity)
    except (AttributeError, OSError):
        pass

    # 2. cgroup v2 cpu.max
    try:
        cpu_max = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
        quota, period = cpu_max.split()
        if quota != "max" and int(quota) > 0 and int(period) > 0:
            return int(int(quota) / int(period))
    except (FileNotFoundError, ValueError, OSError):
        pass

    # 3. cgroup v1 cpu.cfs_quota_us / cpu.cfs_period_us
    try:
        quota_us = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
        period_us = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
        if quota_us > 0 and period_us > 0:
            return int(quota_us / period_us)
    except (FileNotFoundError, ValueError, OSError):
        pass

    # 4. fallback
    return os.cpu_count() or 1


def _run_mfa(
    *,
    executable: str,
    corpus_dir: Path,
    model_path: Path,
    output_dir: Path,
    temp_dir: Path,
    num_jobs: int,
    single_speaker: bool = True,
    use_mp: bool = True,
) -> None:
    executable_path = shutil.which(executable) or (executable if Path(executable).exists() else None)
    if executable_path is None:
        raise FileNotFoundError(f"MFA executable not found: {executable}")
    executable_path = str(Path(executable_path).resolve())
    env = os.environ.copy()
    bin_dir = str(Path(executable_path).parent)
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    lib_dir = Path(bin_dir).parent / "lib"
    if lib_dir.is_dir():
        env["LD_LIBRARY_PATH"] = str(lib_dir) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["MFA_ROOT_DIR"] = str(temp_dir / "mfa_root")
    command = [
        executable_path,
        "align_hf",
        str(corpus_dir),
        str(model_path),
        str(output_dir),
        "--output_format",
        "json",
        "--no_tokenization",
        "--no_use_postgres",
        "--clean",
        "-j",
        str(max(1, num_jobs)),
    ]
    if use_mp:
        command.append("--use_mp")
    if single_speaker:
        command.append("--single_speaker")
    _LOGGER.info("[external_mfa] Running offline aligner: %s", " ".join(command))
    subprocess.run(command, check=True, env=env)


def build_external_mfa_cache(
    *,
    manifests: Sequence[Path],
    source_cache_dir: Path,
    mfa_cache_dir: Path,
    dataset_type: DatasetType,
    piper_config: PiperConfig,
    sample_rate: int,
    hop_length: int,
    executable: str,
    model_path: Path | str,
    num_jobs: int | str = "auto",
    single_speaker: bool = True,
    use_mp: bool = True,
    vits11_mode: str = LEGACY_MODE,
    width_blanks: int = 2,
    controlled_blank_policy: str = CONTROLLED_BLANK_ADAPTIVE,
    runner=_run_mfa,
) -> dict[str, object]:
    """Build/reuse external attention + duration caches for all manifest samples.

    Per-sample pronunciation/alignment failures are written as ``*.mfa_invalid.json``
    and deliberately do not abort the run. Infrastructure failures (missing MFA,
    unusable model, non-zero MFA process exit) remain fatal because silently
    dropping the whole corpus would be more dangerous than stopping preparation.
    """
    if dataset_type != DatasetType.PHONEME_FEATURES:
        raise ValueError("external MFA requires dataset_type=phoneme_features")
    vits11_mode, width_blanks = validate_vits11_mode(vits11_mode, width_blanks)
    controlled_blank_policy = validate_controlled_blank_policy(controlled_blank_policy)
    teacher_projection = (
        CONTROLLED_BLANK_MODE
        if vits11_mode == CONTROLLED_BLANK_MODE
        else "semantic"
    )
    source_cache_dir = Path(source_cache_dir)
    mfa_cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_path)
    resolved_jobs = _resolve_num_jobs(num_jobs)
    model_fingerprint = _model_fingerprint(model_path)
    _validate_mfa_phone_inventory(model_path)
    speaker_map = piper_config.speaker_id_map
    jobs: dict[str, AlignmentJob] = {}
    invalid: dict[str, str] = {}
    cached = 0
    fingerprints: dict[str, str] = {}
    controlled_blank_width_counts: dict[str, int] = (
        {str(blank_width): 0 for blank_width in range(width_blanks, 0, -1)}
        if teacher_projection == CONTROLLED_BLANK_MODE
        else {}
    )
    controlled_blank_zero_semantic_count = 0
    for manifest in manifests:
        if manifest is None or not Path(manifest).exists():
            continue
        for row in csv.reader(Path(manifest).read_text(encoding="utf-8").splitlines(), delimiter="|"):
            speaker_id = speaker_map.get(row[1]) if len(row) >= 6 and speaker_map else None
            # piperVoice manifests place speaker at row[1] only for multi-speaker;
            # stable cache ids are already authoritative, so try the configured map.
            if speaker_map and row[1] not in speaker_map:
                speaker_id = None
            try:
                job = _make_job(source_cache_dir, row, dataset_type, speaker_id, piper_config.phoneme_id_map)
                if job.cache_id in jobs:
                    continue
                spec_length = int(torch.load(job.spec_path, map_location="cpu").shape[1])
                fingerprint = _sample_fingerprint(
                    job,
                    spec_length=spec_length,
                    model_fingerprint=model_fingerprint,
                    sample_rate=sample_rate,
                    hop_length=hop_length,
                    teacher_projection=teacher_projection,
                    width_blanks=width_blanks,
                    controlled_blank_policy=controlled_blank_policy,
                )
                paths = _cache_paths(mfa_cache_dir, job.cache_id)
                if _cached_alignment_is_current(paths, fingerprint):
                    cached += 1
                    if teacher_projection == CONTROLLED_BLANK_MODE:
                        try:
                            cached_meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
                            for blank_width, count in cached_meta.get(
                                "controlled_blank_width_counts", {}
                            ).items():
                                controlled_blank_width_counts[str(blank_width)] = (
                                    controlled_blank_width_counts.get(str(blank_width), 0)
                                    + int(count)
                                )
                            controlled_blank_zero_semantic_count += len(
                                cached_meta.get("controlled_blank_zero_semantic_states", [])
                            )
                        except (OSError, ValueError, TypeError, json.JSONDecodeError):
                            # Fingerprint validation already proved the cache usable;
                            # summary statistics must never invalidate a sample.
                            pass
                    continue
                cached_invalid_reason = _cached_invalid_is_current(paths, fingerprint)
                if cached_invalid_reason is not None:
                    invalid[job.cache_id] = cached_invalid_reason
                    continue
                for name in ("attn", "durations", "meta", "invalid"):
                    paths[name].unlink(missing_ok=True)
                jobs[job.cache_id] = job
                fingerprints[job.cache_id] = fingerprint
            except Exception as exc:  # per-sample data/mapping failure: drop later
                cache_payload = "|".join(row[-4:]) if len(row) >= 5 else row[-1]
                cache_id = stable_cache_id(row[0], cache_payload, speaker_id)
                reason = str(exc)
                if reason.startswith("missing prepared cache file(s):"):
                    raise RuntimeError(
                        "Normal Piper/V4 cache is incomplete before MFA preflight: "
                        f"{reason}"
                    ) from exc
                invalid[cache_id] = reason
                _write_invalid(_cache_paths(mfa_cache_dir, cache_id), reason=reason)

    aligned = 0
    if jobs:
        with tempfile.TemporaryDirectory(prefix="piper-mfa-", dir=mfa_cache_dir) as tmp_name:
            tmp = Path(tmp_name)
            corpus = tmp / "corpus"
            output = tmp / "output"
            corpus.mkdir()
            output.mkdir()
            dictionary_rows: list[str] = []
            for job in jobs.values():
                synthetic = _synthetic_words(job)
                _write_pcm16_wav(corpus / f"{job.cache_id}.wav", torch.load(job.audio_path, map_location="cpu"), sample_rate)
                (corpus / f"{job.cache_id}.lab").write_text(
                    " ".join(word for word, _phones in synthetic), encoding="utf-8"
                )
                dictionary_rows.extend(
                    f"{word}\t{' '.join(phones)}" for word, phones in synthetic
                )
            overlay = _make_hf_model_overlay(model_path, tmp / "russian_mfa", dictionary_rows)
            runner(
                executable=executable,
                corpus_dir=corpus,
                model_path=overlay,
                output_dir=output,
                temp_dir=tmp,
                num_jobs=resolved_jobs,
                single_speaker=single_speaker,
                use_mp=use_mp,
            )
            for cache_id, job in jobs.items():
                paths = _cache_paths(mfa_cache_dir, cache_id)
                try:
                    json_path = output / f"{cache_id}.json"
                    if not json_path.exists():
                        matches = list(output.rglob(f"{cache_id}.json"))
                        if not matches:
                            raise ExternalAlignmentError("MFA produced no JSON alignment")
                        json_path = matches[0]
                    intervals = _read_mfa_phone_intervals(json_path)
                    collapsed = _collapse_logical_phone_intervals(job, intervals)
                    audio = torch.load(job.audio_path, map_location="cpu")
                    audio_seconds = float(audio.numel()) / float(sample_rate)
                    semantic_tokens = tuple(
                        job.tokens[index] for index in semantic_token_indices(job.tokens)
                    )
                    interfaces = _desired_interfaces(
                        semantic_tokens, collapsed, audio_seconds
                    )
                    spec_length = int(torch.load(job.spec_path, map_location="cpu").shape[1])
                    semantic_durations, semantic_attn, frame_boundaries = _quantize_interfaces(
                        interfaces,
                        spec_length=spec_length,
                        sample_rate=sample_rate,
                        hop_length=hop_length,
                    )
                    blank_donations = ()
                    if vits11_mode == CONTROLLED_BLANK_MODE:
                        durations, attn, blank_donations = project_controlled_blanks(
                            semantic_durations,
                            job.tokens,
                            width_blanks=width_blanks,
                            policy=controlled_blank_policy,
                        )
                    else:
                        if any(token.symbol == PAD for token in job.tokens):
                            raise ExternalAlignmentError(
                                f"vits11_mode={vits11_mode!r} requires blankless V4 cache"
                            )
                        durations, attn = semantic_durations, semantic_attn
                    full_frame_boundaries = [0]
                    for duration in durations.tolist():
                        full_frame_boundaries.append(
                            full_frame_boundaries[-1] + int(duration)
                        )
                    torch.save(attn, paths["attn"])
                    torch.save(durations, paths["durations"])
                    meta = {
                        "schema_version": SCHEMA_VERSION,
                        "source": "mfa",
                        "teacher_projection": teacher_projection,
                        "width_blanks": (
                            width_blanks
                            if teacher_projection == CONTROLLED_BLANK_MODE
                            else None
                        ),
                        "controlled_blank_policy": (
                            controlled_blank_policy
                            if teacher_projection == CONTROLLED_BLANK_MODE
                            else None
                        ),
                        "fingerprint": fingerprints[cache_id],
                        "model_fingerprint": model_fingerprint,
                        "phone_map_version": PHONE_MAP_VERSION,
                        "sample_rate": sample_rate,
                        "hop_length": hop_length,
                        "spec_length": spec_length,
                        "text": job.text,
                        "tokens": [
                            {
                                "index": token.index,
                                "symbol": token.symbol,
                                "word_position": token.word_position,
                                "mfa_phones": list(token.mfa_phones),
                                "frames": int(durations[token.index].item()),
                            }
                            for token in job.tokens
                        ],
                        "mfa_phone_intervals": [interval.__dict__ for interval in intervals],
                        "desired_interfaces_seconds": interfaces,
                        "semantic_frame_boundaries": frame_boundaries,
                        "frame_boundaries": full_frame_boundaries,
                        "controlled_blank_width_counts": {
                            str(blank_width): sum(
                                1 for donation in blank_donations
                                if donation.actual_frames == blank_width
                            )
                            for blank_width in range(width_blanks, 0, -1)
                        } if teacher_projection == CONTROLLED_BLANK_MODE else {},
                        "controlled_blank_zero_semantic_states": [
                            {"index": token.index, "symbol": token.symbol}
                            for token in job.tokens
                            if token.symbol != PAD and int(durations[token.index].item()) == 0
                        ] if teacher_projection == CONTROLLED_BLANK_MODE else [],
                        "controlled_blank_donations": [
                            donation.__dict__ for donation in blank_donations
                        ],
                    }
                    paths["meta"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                    paths["invalid"].unlink(missing_ok=True)
                    if teacher_projection == CONTROLLED_BLANK_MODE:
                        for blank_width, count in meta["controlled_blank_width_counts"].items():
                            controlled_blank_width_counts[str(blank_width)] = (
                                controlled_blank_width_counts.get(str(blank_width), 0)
                                + int(count)
                            )
                        controlled_blank_zero_semantic_count += len(
                            meta["controlled_blank_zero_semantic_states"]
                        )
                    aligned += 1
                except Exception as exc:
                    reason = str(exc)
                    invalid[cache_id] = reason
                    for name in ("attn", "durations", "meta"):
                        paths[name].unlink(missing_ok=True)
                    _write_invalid(
                        paths, reason=reason, fingerprint=fingerprints.get(cache_id)
                    )

    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "model_path": str(model_path),
        "model_fingerprint": model_fingerprint,
        "cached": cached,
        "aligned": aligned,
        "invalid": len(invalid),
        "invalid_samples": invalid,
        "teacher_projection": teacher_projection,
        "width_blanks": (
            width_blanks if teacher_projection == CONTROLLED_BLANK_MODE else None
        ),
        "controlled_blank_policy": (
            controlled_blank_policy if teacher_projection == CONTROLLED_BLANK_MODE else None
        ),
        "controlled_blank_width_counts": controlled_blank_width_counts,
        "controlled_blank_zero_semantic_count": controlled_blank_zero_semantic_count,
    }
    (mfa_cache_dir / "external_mfa_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    _LOGGER.info(
        "[external_mfa] cache ready: aligned=%d reused=%d invalid/dropped=%d",
        aligned,
        cached,
        len(invalid),
    )
    return summary
