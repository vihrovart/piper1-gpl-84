"""PiperVoice-specific training entry point built on upstream Piper modules."""

import logging

import torch
from lightning.pytorch.cli import LightningCLI

from .dataset import PiperVoiceVitsDataModule
from .model import PiperVoiceVitsModel


class PiperVoiceLightningCLI(LightningCLI):
    """Link shared model/data arguments for piperVoice extensions."""

    def add_arguments_to_parser(self, parser) -> None:
        """Link VITS model dimensions to the piperVoice data module."""
        parser.link_arguments("data.batch_size", "model.batch_size")
        parser.link_arguments("data.num_symbols", "model.num_symbols")
        parser.link_arguments("model.num_speakers", "data.num_speakers")
        parser.link_arguments("model.sample_rate", "data.sample_rate")
        parser.link_arguments("model.filter_length", "data.filter_length")
        parser.link_arguments("model.hop_length", "data.hop_length")
        parser.link_arguments("model.win_length", "data.win_length")
        parser.link_arguments("model.segment_size", "data.segment_size")
        parser.link_arguments("model.vits11_mode", "data.vits11_mode")
        parser.link_arguments("model.width_blanks", "data.width_blanks")


def main() -> None:
    """Run the piperVoice extension CLI without altering upstream entry points."""
    logging.basicConfig(level=logging.INFO)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    PiperVoiceLightningCLI(PiperVoiceVitsModel, PiperVoiceVitsDataModule)


if __name__ == "__main__":
    main()
