from piper.config import PhonemeType, PiperConfig


def _config(*, intersperse_blank: bool) -> PiperConfig:
    return PiperConfig(
        num_symbols=256,
        num_speakers=1,
        sample_rate=22050,
        espeak_voice="ru",
        phoneme_id_map={"_": [0], "^": [1], "$": [2]},
        phoneme_type=PhonemeType.TEXT,
        intersperse_blank=intersperse_blank,
    )


def test_piper_config_round_trips_blankless_v4_topology():
    original = _config(intersperse_blank=False)
    payload = original.to_dict()
    assert payload["intersperse_blank"] is False
    restored = PiperConfig.from_dict(payload)
    assert restored.intersperse_blank is False


def test_legacy_configs_default_to_intersperse_blank_true():
    payload = _config(intersperse_blank=True).to_dict()
    payload.pop("intersperse_blank")
    assert PiperConfig.from_dict(payload).intersperse_blank is True
