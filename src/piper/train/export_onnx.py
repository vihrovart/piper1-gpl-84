#!/usr/bin/env python3

import argparse
import logging
from pathlib import Path
from typing import Optional

import torch

from .vits.lightning import VitsModel

_LOGGER = logging.getLogger(__name__)
OPSET_VERSION = 15


def main() -> None:
    """Export the clean V4 VITS1 runtime contract to ONNX."""
    torch.manual_seed(1234)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", required=True, help="Path to model checkpoint (.ckpt)"
    )
    parser.add_argument(
        "--output-file", required=True, help="Path to output file (.onnx)"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to the console"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    _LOGGER.debug(args)

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint)

    # pylint: disable=no-value-for-parameter
    model = VitsModel.load_from_checkpoint(checkpoint_path, map_location="cpu")
    model_g = model.model_g
    model_g.eval()

    # This exporter intentionally targets only the new logical-phone V4 runtime.
    if not getattr(model_g, "use_text_features", False):
        raise ValueError(
            "V4 ONNX export requires use_text_features=true; "
            "legacy text-only export is intentionally unsupported"
        )
    if getattr(model_g, "dp_det", None) is None:
        raise ValueError(
            "V4 ONNX export requires dual_duration_predictor=true"
        )

    with torch.no_grad():
        model_g.dec.remove_weight_norm()

    def infer_forward(
        text,
        text_lengths,
        stress_ids,
        word_position_ids,
        scales,
        sdp_ratio,
        duration_overrides,
        sid=None,
    ):
        noise_scale = scales[0]
        length_scale = scales[1]
        noise_scale_w = scales[2]
        audio = model_g.infer(
            text,
            text_lengths,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
            sdp_ratio=sdp_ratio[0],
            sid=sid,
            stress_ids=stress_ids,
            word_position_ids=word_position_ids,
            duration_overrides=duration_overrides,
        )[0].unsqueeze(1)
        return audio

    model_g.forward = infer_forward  # type: ignore[method-assign,assignment]

    num_symbols = model_g.n_vocab
    num_speakers = model_g.n_speakers
    dummy_input_length = 50

    sequences = torch.randint(
        low=0, high=num_symbols, size=(1, dummy_input_length), dtype=torch.long
    )
    sequence_lengths = torch.LongTensor([sequences.size(1)])
    stress_ids = torch.zeros_like(sequences)
    word_position_ids = torch.zeros_like(sequences)

    sid: Optional[torch.LongTensor] = None
    if num_speakers > 1:
        sid = torch.LongTensor([0])

    # noise_scale, length_scale, noise_scale_w
    scales = torch.FloatTensor([0.667, 1.0, 0.8])
    # Explicit runtime control. 0.0 = deterministic DP, 1.0 = SDP.
    sdp_ratio = torch.FloatTensor([float(model.hparams.sdp_ratio)])
    # 0 means "keep the DP prediction". Positive values replace the
    # post-DP duration with an exact latent-frame count.
    duration_overrides = torch.zeros(
        (1, 1, dummy_input_length), dtype=torch.float32
    )

    dummy_input = (
        sequences,
        sequence_lengths,
        stress_ids,
        word_position_ids,
        scales,
        sdp_ratio,
        duration_overrides,
        sid,
    )

    input_names = [
        "input",
        "input_lengths",
        "stress_ids",
        "word_position_ids",
        "scales",
        "sdp_ratio",
        "duration_overrides",
        "sid",
    ]
    dynamic_axes = {
        "input": {0: "batch_size", 1: "phonemes"},
        "input_lengths": {0: "batch_size"},
        "stress_ids": {0: "batch_size", 1: "phonemes"},
        "word_position_ids": {0: "batch_size", 1: "phonemes"},
        "duration_overrides": {0: "batch_size", 2: "phonemes"},
        "output": {0: "batch_size", 2: "time"},
    }

    torch.onnx.export(
        model=model_g,
        args=dummy_input,
        f=output_path,
        verbose=False,
        opset_version=OPSET_VERSION,
        input_names=input_names,
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )
    _LOGGER.info("Exported V4 model to %s", output_path)


if __name__ == "__main__":
    main()
