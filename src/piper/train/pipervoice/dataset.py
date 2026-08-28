"""piperVoice data module with deterministic explicit-manifest handling."""

import csv
import json
import logging
import multiprocessing
from pathlib import Path
from typing import Optional, Union

from concurrent.futures import ProcessPoolExecutor, as_completed

from piper.config import PiperConfig
from piper.phoneme_ids import DEFAULT_PHONEME_ID_MAP
from piper.train.vits.dataset import CachedUtterance, DatasetType, UtteranceCollate, VitsDataModule, VitsDataset
from torch.utils.data import DataLoader, Dataset, random_split

from .mfa_teacher_modes import (
    CONTROLLED_BLANK_ADAPTIVE,
    CONTROLLED_BLANK_MODE,
    validate_controlled_blank_policy,
    validate_vits11_mode,
)
from .preparation import initialize_worker, process_utterance, stable_cache_id

_LOGGER = logging.getLogger(__name__)


def _manifest_text_and_cache_payload(row: list[str], dataset_type: DatasetType) -> tuple[str, str]:
    if dataset_type == DatasetType.PHONEME_FEATURES:
        if len(row) < 5:
            raise ValueError(
                "phoneme_features rows must end with "
                "text|phoneme_ids|stress_ids|word_position_ids"
            )
        text = row[-4]
        return text, "|".join(row[-4:])
    if dataset_type == DatasetType.PHONEME_IDS:
        return row[-2], row[-2]
    return row[-1], row[-1]


class PiperVoiceVitsDataModule(VitsDataModule):
    """Upstream data module extended with piperVoice deterministic splits."""

    def __init__(
        self,
        *args,
        validation_csv_path: Optional[Union[str, Path]] = None,
        test_csv_path: Optional[Union[str, Path]] = None,
        prepare_workers: int = 1,
        external_mfa: bool = False,
        mfa_cache_dir: Optional[Union[str, Path]] = None,
        intersperse_blank: bool = True,
        vits11_mode: str = "legacy",
        width_blanks: int = 2,
        controlled_blank_policy: str = CONTROLLED_BLANK_ADAPTIVE,
        **kwargs,
    ) -> None:
        """Accept piperVoice manifest settings while retaining upstream behavior."""
        super().__init__(*args, **kwargs)
        self.prepare_data_per_node = False
        self.validation_csv_path = (
            Path(validation_csv_path) if validation_csv_path is not None else None
        )
        self.test_csv_path = Path(test_csv_path) if test_csv_path is not None else None
        self.prepare_workers = prepare_workers
        self.external_mfa = bool(external_mfa)
        self.mfa_cache_dir = Path(mfa_cache_dir) if mfa_cache_dir is not None else None
        self.intersperse_blank = bool(intersperse_blank)
        self.vits11_mode, self.width_blanks = validate_vits11_mode(
            vits11_mode, width_blanks
        )
        self.controlled_blank_policy = validate_controlled_blank_policy(
            controlled_blank_policy
        )
        expected_blanks = self.vits11_mode == CONTROLLED_BLANK_MODE
        self.teacher_projection = (
            CONTROLLED_BLANK_MODE if expected_blanks else "semantic"
        )
        if self.external_mfa and self.intersperse_blank != expected_blanks:
            raise ValueError(
                f"external_mfa vits11_mode={self.vits11_mode!r} requires "
                f"intersperse_blank={str(expected_blanks).lower()}"
            )
        if self.external_mfa and self.dataset_type != DatasetType.PHONEME_FEATURES:
            raise ValueError("external_mfa requires dataset_type=phoneme_features")
        if self.external_mfa and self.mfa_cache_dir is None:
            raise ValueError("external_mfa requires mfa_cache_dir")
        if self.test_csv_path is not None and self.validation_csv_path is None:
            raise ValueError("test_csv_path requires validation_csv_path")

    def prepare_data(self) -> None:
        """Prepare each explicit split with order-independent cache identifiers."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.phonemes_path is None:
            phoneme_id_map = DEFAULT_PHONEME_ID_MAP
            if self.phoneme_type.value == "pinyin":
                from piper.phonemize_chinese import PHONEME_TO_ID

                phoneme_id_map = PHONEME_TO_ID
        else:
            with open(self.phonemes_path, "r", encoding="utf-8") as phonemes_file:
                phoneme_id_map = json.load(phonemes_file)
        for phoneme, ids in list(phoneme_id_map.items()):
            if not isinstance(ids, list):
                phoneme_id_map[phoneme] = [ids]
        self.piper_config = PiperConfig(
            num_symbols=self.num_symbols,
            num_speakers=self.num_speakers,
            sample_rate=self.sample_rate,
            espeak_voice=self.espeak_voice,
            phoneme_id_map=phoneme_id_map,
            phoneme_type=self.phoneme_type,
            piper_version="1.6.0",
            vowel_clusters=self.vowel_clusters,
            intersperse_blank=self.intersperse_blank,
        )
        manifests = [self.csv_path]
        if self.validation_csv_path is not None:
            manifests.append(self.validation_csv_path)
        if self.test_csv_path is not None:
            manifests.append(self.test_csv_path)
        speaker_ids = {}
        if self.is_multispeaker:
            for manifest in manifests:
                with open(manifest, "r", encoding="utf-8") as csv_file:
                    for row in csv.reader(csv_file, delimiter="|"):
                        speaker_ids.setdefault(row[1], len(speaker_ids))
            self.piper_config.speaker_id_map = speaker_ids
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(self.piper_config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

        tasks = []
        seen = set()
        for manifest in manifests:
            with open(manifest, "r", encoding="utf-8") as csv_file:
                for row in csv.reader(csv_file, delimiter="|"):
                    speaker_id = speaker_ids.get(row[1]) if self.is_multispeaker else None
                    _text, cache_payload = _manifest_text_and_cache_payload(
                        row, self.dataset_type
                    )
                    cache_id = stable_cache_id(row[0], cache_payload, speaker_id)
                    if cache_id in seen:
                        continue
                    seen.add(cache_id)
                    tasks.append((self.cache_dir, self.audio_dir, self.dataset_type, self.espeak_voice, self.sample_rate, self.trim_silence, self.keep_seconds_before_silence, self.keep_seconds_after_silence, self.filter_length, self.hop_length, self.win_length, phoneme_id_map, row, speaker_id, self.phoneme_type, self.vowel_clusters))
        if self.prepare_workers > 1:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=self.prepare_workers, mp_context=context, initializer=initialize_worker) as executor:
                for future in as_completed([executor.submit(process_utterance, task) for task in tasks]):
                    future.result()
        else:
            for task in tasks:
                process_utterance(task)

    def validate_external_mfa_cache(self) -> None:
        """Validate that the external MFA cache is complete.

        Called during setup() when external_mfa=true. If the cache is
        incomplete or stale, training fails with a clear message directing
        the operator to run the explicit cache-prebuild command.

        Per-sample MFA failures are marked with *.mfa_invalid.json and
        those samples are dropped. But missing/unprepared cache is an error.
        """
        if not self.external_mfa:
            return

        manifests = [self.csv_path]
        if self.validation_csv_path is not None:
            manifests.append(self.validation_csv_path)
        if self.test_csv_path is not None:
            manifests.append(self.test_csv_path)

        missing_cache = 0
        invalid_samples = 0
        valid_samples = 0

        for manifest in manifests:
            with open(manifest, "r", encoding="utf-8") as csv_file:
                for row in csv.reader(csv_file, delimiter="|"):
                    speaker_id = self.piper_config.speaker_id_map.get(row[1]) if self.is_multispeaker else None
                    _text, cache_payload = _manifest_text_and_cache_payload(
                        row, self.dataset_type
                    )
                    cache_id = stable_cache_id(row[0], cache_payload, speaker_id)

                    assert self.mfa_cache_dir is not None
                    attn_path = self.mfa_cache_dir / f"{cache_id}.mfa_attn.pt"
                    durations_path = self.mfa_cache_dir / f"{cache_id}.mfa_durations.pt"
                    meta_path = self.mfa_cache_dir / f"{cache_id}.mfa_alignment.json"
                    invalid_path = self.mfa_cache_dir / f"{cache_id}.mfa_invalid.json"

                    if invalid_path.exists():
                        invalid_samples += 1
                        continue

                    if attn_path.exists() and durations_path.exists() and meta_path.exists():
                        try:
                            meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            missing_cache += 1
                            continue
                        if (
                            str(meta.get("teacher_projection", "semantic"))
                            != self.teacher_projection
                            or (
                                self.teacher_projection == CONTROLLED_BLANK_MODE
                                and (
                                    int(meta.get("width_blanks", -1)) != self.width_blanks
                                    or str(meta.get("controlled_blank_policy", ""))
                                    != self.controlled_blank_policy
                                )
                            )
                        ):
                            missing_cache += 1
                            continue
                        valid_samples += 1
                        continue

                    # Neither valid cache nor valid invalid marker —
                    # this means preprocessing is incomplete/stale.
                    missing_cache += 1

        if missing_cache > 0:
            raise RuntimeError(
                f"External MFA cache is incomplete/stale: {missing_cache} sample(s) "
                f"lack valid cache and invalid markers.\n"
                f"Run tools/mfa/build-cache.sh before training.\n"
                f"Valid: {valid_samples}, Invalid (dropped): {invalid_samples}, "
                f"Missing: {missing_cache}"
            )

        _LOGGER.info(
            "[external_mfa] Cache validation passed: %d valid, %d invalid (dropped)",
            valid_samples,
            invalid_samples,
        )

    def setup(self, stage: str | None = None) -> None:
        """Load deterministic split datasets from the shared prepared cache."""
        if self.piper_config is None:
            self.piper_config = PiperConfig.from_dict(json.loads(self.config_path.read_text(encoding="utf-8")))
        assert self.piper_config is not None

        # Validate external MFA cache before loading datasets.
        # This ensures preprocessing is complete and fails fast with a clear message.
        self.validate_external_mfa_cache()

        def load_manifest(manifest: Path) -> VitsDataset:
            utterances = []
            dropped_external = 0
            for row in csv.reader(manifest.read_text(encoding="utf-8").splitlines(), delimiter="|"):
                speaker_id = self.piper_config.speaker_id_map.get(row[1]) if self.is_multispeaker else None
                _text, cache_payload = _manifest_text_and_cache_payload(
                    row, self.dataset_type
                )
                cache_id = stable_cache_id(row[0], cache_payload, speaker_id)
                paths = (
                    self.cache_dir / f"{cache_id}.phonemes.pt",
                    self.cache_dir / f"{cache_id}.audio.pt",
                    self.cache_dir / f"{cache_id}.spec.pt",
                )
                feature_paths = (
                    self.cache_dir / f"{cache_id}.stress.pt",
                    self.cache_dir / f"{cache_id}.word_positions.pt",
                )
                external_paths = (
                    self.mfa_cache_dir / f"{cache_id}.mfa_attn.pt",
                    self.mfa_cache_dir / f"{cache_id}.mfa_durations.pt",
                ) if self.mfa_cache_dir is not None else ()
                required_paths = list(paths)
                if self.dataset_type == DatasetType.PHONEME_FEATURES:
                    required_paths.extend(feature_paths)
                if self.external_mfa:
                    if not all(path.exists() for path in external_paths):
                        dropped_external += 1
                        continue
                    required_paths.extend(external_paths)
                if all(path.exists() for path in required_paths):
                    text_path = self.cache_dir / f"{cache_id}.txt"
                    utterances.append(
                        CachedUtterance(
                            phoneme_ids_path=paths[0],
                            audio_norm_path=paths[1],
                            audio_spec_path=paths[2],
                            text=(
                                text_path.read_text(encoding="utf-8")
                                if text_path.exists()
                                else None
                            ),
                            speaker_id=speaker_id,
                            stress_ids_path=(
                                feature_paths[0]
                                if self.dataset_type == DatasetType.PHONEME_FEATURES
                                else None
                            ),
                            word_position_ids_path=(
                                feature_paths[1]
                                if self.dataset_type == DatasetType.PHONEME_FEATURES
                                else None
                            ),
                            hard_alignment_path=(external_paths[0] if self.external_mfa else None),
                            external_durations_path=(external_paths[1] if self.external_mfa else None),
                        )
                    )
            if self.external_mfa:
                _LOGGER.info(
                    "[external_mfa] %s: using %d aligned sample(s), dropped %d without valid alignment",
                    manifest,
                    len(utterances),
                    dropped_external,
                )
            return VitsDataset(utterances)

        if self.validation_csv_path is None:
            full_dataset = load_manifest(self.csv_path)
            validation_size = int(len(full_dataset) * self.validation_split)
            train_size = len(full_dataset) - validation_size - self.num_test_examples
            self.train_dataset, self.test_dataset, self.val_dataset = random_split(
                full_dataset, [train_size, self.num_test_examples, validation_size]
            )
        else:
            self.train_dataset = load_manifest(self.csv_path)
            self.val_dataset = load_manifest(self.validation_csv_path)
            self.test_dataset = load_manifest(self.test_csv_path) if self.test_csv_path else VitsDataset([])

    def _make_dataloader(self, dataset: Dataset, shuffle: bool = False, drop_last: bool = False) -> DataLoader:
        """Use upstream batching with piperVoice train shuffle semantics."""
        kwargs = {"collate_fn": UtteranceCollate(self.is_multispeaker, self.segment_size), "batch_size": self.batch_size, "num_workers": self.num_workers, "shuffle": shuffle, "drop_last": drop_last, "pin_memory": True}
        if self.num_workers > 0:
            kwargs.update({"persistent_workers": True, "prefetch_factor": 4})
        return DataLoader(dataset, **kwargs)
