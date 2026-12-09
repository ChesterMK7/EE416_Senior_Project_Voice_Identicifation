"""The sherpa-onnx import, shared by speech-to-text and text-to-speech."""


def get_sherpa():
    try:
        import sherpa_onnx
    except (ImportError, OSError) as e:
        raise RuntimeError(
            f"Speech needs the 'sherpa-onnx' package: pip install sherpa-onnx ({e})"
        ) from e
    return sherpa_onnx
