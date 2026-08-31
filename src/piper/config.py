"""Piper configuration"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Mapping, Optional, Sequence, Set, Tuple

DEFAULT_NOISE_SCALE: Final = 0.667
DEFAULT_LENGTH_SCALE: Final = 1.0
DEFAULT_NOISE_W_SCALE: Final = 0.8
DEFAULT_SDP_RATIO: Final = 0.0

DEFAULT_HOP_LENGTH: Final = 256


@dataclass(frozen=True)
class DurationOverride:
    """Inference-only fixed duration for one logical token."""

    frames: Optional[int] = None
    milliseconds: Optional[float] = None

    @staticmethod
    def from_dict(data: Mapping[str, Any]) -> "DurationOverride":
        if not isinstance(data, Mapping):
            raise ValueError("duration override must be an object")

        keys = set(data)
        if keys == {"frames"}:
            value = data["frames"]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("duration override frames must be an integer >= 1")
            return DurationOverride(frames=int(value))

        if keys == {"milliseconds"}:
            value = data["milliseconds"]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or float(value) <= 0
            ):
                raise ValueError(
                    "duration override milliseconds must be a number > 0"
                )
            return DurationOverride(milliseconds=float(value))

        raise ValueError(
            "duration override must contain exactly one of: frames, milliseconds"
        )

    def to_dict(self) -> dict[str, Any]:
        if self.frames is not None:
            return {"frames": self.frames}
        assert self.milliseconds is not None
        return {"milliseconds": self.milliseconds}

    def to_frames(self, *, sample_rate: int, hop_length: int) -> int:
        if self.frames is not None:
            return self.frames
        assert self.milliseconds is not None
        raw_frames = (
            self.milliseconds * float(sample_rate) / (1000.0 * float(hop_length))
        )
        return max(1, int(raw_frames + 0.5))


def _parse_duration_overrides(
    raw: Any,
    phoneme_id_map: Mapping[str, Sequence[int]],
) -> dict[str, DurationOverride]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("inference.duration_overrides must be an object")

    parsed: dict[str, DurationOverride] = {}
    for symbol, spec in raw.items():
        if not isinstance(symbol, str):
            raise ValueError("duration override token names must be strings")
        ids = phoneme_id_map.get(symbol)
        if ids is None:
            raise ValueError(
                f"duration override token is not in phoneme_id_map: {symbol!r}"
            )
        if len(ids) != 1:
            raise ValueError(
                f"duration override token must map to exactly one id: {symbol!r}"
            )
        parsed[symbol] = DurationOverride.from_dict(spec)
    return parsed


class PhonemeType(str, Enum):
    ESPEAK = "espeak"
    TEXT = "text"
    PINYIN = "pinyin"  # zh-CN
    HEBREW = "hebrew"  # he-IL: Nakdimon niqqud + IPA G2P


@dataclass
class PiperConfig:
    """Piper configuration"""

    num_symbols: int
    """Number of phonemes."""

    num_speakers: int
    """Number of speakers."""

    sample_rate: int
    """Sample rate of output audio."""

    espeak_voice: str
    """Name of espeak-ng voice or alphabet."""

    phoneme_id_map: Mapping[str, Sequence[int]]
    """Phoneme -> [id,]."""

    phoneme_type: PhonemeType
    """espeak or text."""

    speaker_id_map: Mapping[str, int] = field(default_factory=dict)
    """Speaker -> id"""

    piper_version: Optional[str] = None

    # Inference settings
    length_scale: float = DEFAULT_LENGTH_SCALE
    noise_scale: float = DEFAULT_NOISE_SCALE
    noise_w_scale: float = DEFAULT_NOISE_W_SCALE
    sdp_ratio: float = DEFAULT_SDP_RATIO
    duration_overrides: Mapping[str, DurationOverride] = field(default_factory=dict)

    # V4 frontend topology. Standard VITS uses synthetic inter-phone blanks;
    # external-MFA training can use the semantic blankless timeline instead.
    intersperse_blank: bool = True

    hop_length: int = DEFAULT_HOP_LENGTH

    vowel_clusters: Optional[Set[Tuple[str, ...]]] = None
    """Clusters of vowels to merge into a single 'phoneme'.

    Example: ("a", "ɪ") -> "aɪ"
    The final cluster phoneme must be present in the id map.
    """

    default_speaker_id: int = 0
    """Id of the default speaker for multi-speaker voices."""

    @staticmethod
    def from_dict(config: dict[str, Any]) -> "PiperConfig":
        """Load configuration from a dictionary."""
        inference = config.get("inference", {})
        vowel_clusters = config.get("vowel_clusters", {})

        return PiperConfig(
            num_symbols=config["num_symbols"],
            num_speakers=config["num_speakers"],
            sample_rate=config["audio"]["sample_rate"],
            noise_scale=inference.get("noise_scale", DEFAULT_NOISE_SCALE),
            length_scale=inference.get("length_scale", DEFAULT_LENGTH_SCALE),
            noise_w_scale=inference.get("noise_w", DEFAULT_NOISE_W_SCALE),
            sdp_ratio=inference.get("sdp_ratio", DEFAULT_SDP_RATIO),
            duration_overrides=_parse_duration_overrides(
                inference.get("duration_overrides", {}), config["phoneme_id_map"]
            ),
            intersperse_blank=bool(config.get("intersperse_blank", True)),
            #
            espeak_voice=config["espeak"]["voice"],
            phoneme_id_map=config["phoneme_id_map"],
            phoneme_type=PhonemeType(config.get("phoneme_type", PhonemeType.ESPEAK)),
            speaker_id_map=config.get("speaker_id_map", {}),
            #
            piper_version=config.get("piper_version"),
            #
            hop_length=config.get("hop_length", DEFAULT_HOP_LENGTH),
            #
            vowel_clusters=(
                {tuple(vc) for vc in vowel_clusters} if vowel_clusters else None
            ),
            #
            default_speaker_id=config.get("default_speaker_id", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a dictionary."""
        config_dict = {
            "audio": {
                "sample_rate": self.sample_rate,
            },
            "espeak": {
                "voice": self.espeak_voice,
            },
            "phoneme_type": self.phoneme_type.value,
            "num_symbols": self.num_symbols,
            "num_speakers": self.num_speakers,
            "inference": {
                "noise_scale": self.noise_scale,
                "length_scale": self.length_scale,
                "noise_w": self.noise_w_scale,
                "sdp_ratio": self.sdp_ratio,
            },
            "phoneme_id_map": self.phoneme_id_map,
            "intersperse_blank": self.intersperse_blank,
            "speaker_id_map": self.speaker_id_map,
            "hop_length": self.hop_length,
            "default_speaker_id": self.default_speaker_id,
        }

        if self.duration_overrides:
            config_dict["inference"]["duration_overrides"] = {
                symbol: override.to_dict()
                for symbol, override in self.duration_overrides.items()
            }

        if self.piper_version:
            config_dict["piper_version"] = self.piper_version

        if self.vowel_clusters:
            config_dict["vowel_clusters"] = [
                list(vc) for vc in sorted(self.vowel_clusters)
            ]

        return config_dict


@dataclass
class SynthesisConfig:
    """Configuration for Piper synthesis."""

    speaker_id: Optional[int] = None
    """Index of speaker to use (multi-speaker voices only)."""

    length_scale: Optional[float] = None
    """Phoneme length scale (< 1 is faster, > 1 is slower)."""

    noise_scale: Optional[float] = None
    """Amount of generator noise to add."""

    noise_w_scale: Optional[float] = None
    """Amount of phoneme width noise to add."""

    sdp_ratio: Optional[float] = None
    """Blend between deterministic DP (0) and stochastic DP (1)."""

    normalize_audio: bool = True
    """Enable/disable scaling audio samples to fit full range."""

    volume: float = 1.0
    """Multiplier for audio samples (< 1 is quieter, > 1 is louder)."""
