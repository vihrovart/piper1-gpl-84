from pathlib import Path

import torch

from piper.train.vits.dataset import CachedUtterance, UtteranceCollate, VitsDataset


def _cached(tmp_path: Path) -> CachedUtterance:
    phonemes = torch.tensor([1, 2, 3], dtype=torch.long)
    spec = torch.randn(5, 6)
    audio = torch.randn(2000)
    durations = torch.tensor([1, 3, 2], dtype=torch.long)
    attn = torch.zeros(6, 3, dtype=torch.uint8)
    offset = 0
    for index, duration in enumerate(durations.tolist()):
        attn[offset : offset + duration, index] = 1
        offset += duration
    paths = {}
    for name, tensor in {
        "phonemes": phonemes,
        "spec": spec,
        "audio": audio,
        "stress": torch.tensor([0, 1, 0]),
        "word": torch.tensor([0, 1, 0]),
        "attn": attn,
        "durations": durations,
    }.items():
        path = tmp_path / f"{name}.pt"
        torch.save(tensor, path)
        paths[name] = path
    return CachedUtterance(
        phoneme_ids_path=paths["phonemes"],
        audio_norm_path=paths["audio"],
        audio_spec_path=paths["spec"],
        stress_ids_path=paths["stress"],
        word_position_ids_path=paths["word"],
        hard_alignment_path=paths["attn"],
        external_durations_path=paths["durations"],
    )


def test_dataset_loads_and_collates_cached_alignment_without_rebuilding(tmp_path):
    utterance = VitsDataset([_cached(tmp_path)])[0]
    batch = UtteranceCollate(False, 8192)([utterance])
    assert batch.hard_alignment is not None
    assert batch.external_durations is not None
    assert tuple(batch.hard_alignment.shape) == (1, 1, 6, 3)
    assert batch.external_durations[0, 0, :3].tolist() == [1, 3, 2]
    assert batch.hard_alignment[0, 0].sum(dim=0).long().tolist() == [1, 3, 2]


def test_collate_rejects_alignment_that_disagrees_with_cached_durations(tmp_path):
    utterance = VitsDataset([_cached(tmp_path)])[0]
    assert utterance.hard_alignment is not None
    utterance.hard_alignment[0] = torch.tensor([0, 1, 0])
    try:
        UtteranceCollate(False, 8192)([utterance])
    except ValueError as exc:
        assert "exactly one alignment owner" in str(exc) or "column sums" in str(exc)
    else:
        raise AssertionError("invalid external alignment was accepted")


def test_collate_accepts_zero_duration_structural_alignment_owner(tmp_path):
    utterance = VitsDataset([_cached(tmp_path)])[0]
    assert utterance.external_durations is not None
    assert utterance.hard_alignment is not None
    utterance.external_durations[0] = 0
    utterance.external_durations[1] = 4
    utterance.hard_alignment[:, 0] = 0
    utterance.hard_alignment[0, 1] = 1

    batch = UtteranceCollate(False, 8192)([utterance])

    assert batch.external_durations is not None
    assert batch.external_durations[0, 0, :3].tolist() == [0, 4, 2]


def test_collate_rejects_negative_external_duration(tmp_path):
    utterance = VitsDataset([_cached(tmp_path)])[0]
    assert utterance.external_durations is not None
    utterance.external_durations[0] = -1

    try:
        UtteranceCollate(False, 8192)([utterance])
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("negative external duration was accepted")
