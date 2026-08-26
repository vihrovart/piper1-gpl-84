#!/usr/bin/env python3
import argparse
import json
import logging
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

from ..config import PiperConfig
from .vits.lightning import VitsModel
from .vits.utils import audio_float_to_int16

_LOGGER = logging.getLogger("piper_train.infer")


def _compile_v4_text(text: str, phoneme_id_map, *, intersperse_blank: bool = True):
    """Compile text through the project's one public V4 frontend entry point."""
    from src.phonemizer.sequence_compiler import compile_v4_text

    return compile_v4_text(
        text,
        require_stress=False,
        id_map=phoneme_id_map,
        intersperse_blank=intersperse_blank,
    )


def main() -> None:
    """Run clean V4 Torch inference from JSON lines on stdin."""
    logging.basicConfig(level=logging.DEBUG)
    parser = argparse.ArgumentParser(prog="piper_train.infer")
    parser.add_argument(
        "--checkpoint", required=True, help="Path to model checkpoint (.ckpt)"
    )
    parser.add_argument(
        "--config", required=True, help="Path to JSON voice config file"
    )
    parser.add_argument("--output-dir", required=True, help="Path to write WAV files")
    parser.add_argument("--noise-scale", type=float, default=0.667)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--noise-w", type=float, default=0.8)
    parser.add_argument(
        "--sdp-ratio",
        type=float,
        default=0.0,
        help="Duration blend in log space: 0=deterministic DP, 1=SDP",
    )
    args = parser.parse_args()
    if not 0.0 <= args.sdp_ratio <= 1.0:
        parser.error("--sdp-ratio must be in [0, 1]")

    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as config_file:
        config = PiperConfig.from_dict(json.load(config_file))

    sample_rate = config.sample_rate
    model = VitsModel.load_from_checkpoint(args.checkpoint, map_location="cpu")
    if not getattr(model.model_g, "use_text_features", False):
        raise ValueError("V4 Torch inference requires use_text_features=true")
    if getattr(model.model_g, "dp_det", None) is None:
        raise ValueError("V4 Torch inference requires dual_duration_predictor=true")

    model.eval()
    with torch.no_grad():
        model.model_g.dec.remove_weight_norm()

    for i, line in enumerate(sys.stdin):
        line = line.strip()
        if not line:
            continue

        utt = json.loads(line)
        utt_id = str(i)
        text = utt["text"]
        speaker_id = utt.get("speaker_id")
        if (speaker_id is None) and (config.num_speakers > 1):
            speaker_id = 0

        compiled = _compile_v4_text(
            text,
            config.phoneme_id_map,
            intersperse_blank=config.intersperse_blank,
        )
        if not compiled.phone_ids:
            _LOGGER.warning("No phonemes for utterance %s: %s", utt_id, text)
            continue

        phoneme_ids = list(compiled.phone_ids)
        text_tensor = torch.LongTensor(phoneme_ids).unsqueeze(0)
        text_lengths = torch.LongTensor([len(phoneme_ids)])
        stress_ids = torch.LongTensor(compiled.stress_ids).unsqueeze(0)
        word_position_ids = torch.LongTensor(compiled.word_position_ids).unsqueeze(0)
        scales = [args.noise_scale, args.length_scale, args.noise_w]
        sid = torch.LongTensor([speaker_id]) if speaker_id is not None else None

        start_time = time.perf_counter()
        sentence_audio = (
            model(
                text_tensor,
                text_lengths,
                scales,
                sid=sid,
                stress_ids=stress_ids,
                word_position_ids=word_position_ids,
                sdp_ratio=args.sdp_ratio,
            )
            .detach()
            .numpy()
        )
        end_time = time.perf_counter()
        audio = audio_float_to_int16(sentence_audio)

        audio_duration_sec = audio.shape[-1] / sample_rate
        infer_sec = end_time - start_time
        real_time_factor = (
            infer_sec / audio_duration_sec if audio_duration_sec > 0 else 0.0
        )
        _LOGGER.debug(
            "Real-time factor for %s: %0.2f (infer=%0.2f sec, audio=%0.2f sec)",
            i + 1,
            real_time_factor,
            infer_sec,
            audio_duration_sec,
        )

        output_path = args.output_dir / f"{utt_id}.wav"
        wav_file: wave.Wave_write = wave.open(str(output_path), "wb")
        with wav_file:
            wav_file.setframerate(sample_rate)
            wav_file.setsampwidth(2)
            wav_file.setnchannels(1)
            wav_file.writeframes(audio.tobytes())


if __name__ == "__main__":
    main()
