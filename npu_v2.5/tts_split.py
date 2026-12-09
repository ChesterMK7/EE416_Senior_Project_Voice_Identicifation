"""
Text-to-speech with the vocoder on the NPU.

A Piper voice (VITS) is two parts. The front (text encoder, duration predictor, flow) makes a
latent `z`, [channels x frames]; its length depends on the text, so it stays on the CPU in float.
The decoder (HiFi-GAN: convolutions only, ~58% of the time) turns z into audio, and it can run
in FIXED-SIZE windows, so it is quantized to int8 with a static shape and runs on the NPU.

    <voice>.front.onnx   the voice cut off just before the decoder (float, CPU, run by sherpa-onnx
                         with its own phonemizer: sherpa hands back z in place of audio)
    <voice>.dec_npu.onnx the decoder, int8, input [1, channels, TTS_DEC_FRAMES]

The decoder runs on windows of TTS_DEC_FRAMES frames that overlap by TTS_DEC_CONTEXT frames each
side (the edges are thrown away), which matches decoding the whole thing to ~40 dB.
`quantize.quantize_tts` makes both files; `SplitEngine` is used by tts.py in place of sherpa's.
"""

from types import SimpleNamespace

import numpy as np

from config import NPU_PROVIDER, NPU_WARMUP_RUNS, ONNX_THREADS, TTS_DEC_CONTEXT, TTS_DEC_FRAMES


def front_path(onnx_file):
    return onnx_file.with_name(onnx_file.stem + ".front.onnx")


def dec_path(onnx_file):
    return onnx_file.with_name(onnx_file.stem + ".dec_npu.onnx")


def windows_of(z, frames=None, context=None):
    """z (channels, F) -> list of (channels, frames) windows; each keeps `core` frames of its own."""
    frames, context = frames or TTS_DEC_FRAMES, context if context is not None else TTS_DEC_CONTEXT
    core = frames - 2 * context
    count = max(1, -(-z.shape[1] // core))
    padded = np.zeros((z.shape[0], context + count * core + context), dtype=np.float32)
    padded[:, context:context + z.shape[1]] = z
    return [padded[:, i * core:i * core + frames] for i in range(count)]


class SplitEngine:
    """Looks like sherpa's OfflineTts: .generate(text, sid, speed) -> .samples, .sample_rate."""

    def __init__(self, front, dec_session, sample_rate, npu):
        self.front, self.dec, self.sample_rate, self.npu = front, dec_session, sample_rate, npu
        self.input_name = dec_session.get_inputs()[0].name
        self.channels = dec_session.get_inputs()[0].shape[1]
        probe = np.zeros((1, self.channels, TTS_DEC_FRAMES), dtype=np.float32)
        self.hop = self.dec.run(None, {self.input_name: probe})[0].shape[-1] // TTS_DEC_FRAMES
        for _ in range(NPU_WARMUP_RUNS if npu else 0):
            self.dec.run(None, {self.input_name: probe})

    def decode(self, z):
        """One sentence's latent (channels, F) -> audio, window by window."""
        core_from = TTS_DEC_CONTEXT * self.hop
        core_to = (TTS_DEC_FRAMES - TTS_DEC_CONTEXT) * self.hop
        pieces = [self.dec.run(None, {self.input_name: w[np.newaxis]})[0][0, 0][core_from:core_to]
                  for w in windows_of(z)]
        return np.concatenate(pieces)[: z.shape[1] * self.hop]

    def generate(self, text, sid=0, speed=1.0):
        latents = []

        def collect(samples, progress):  # one call per sentence: that sentence's z, flattened
            latents.append(np.asarray(samples, dtype=np.float32))
            return 1

        self.front.generate(text, sid=sid, speed=speed, callback=collect)
        audio = []
        for flat in latents:
            if flat.size == 0 or flat.size % self.channels or not np.isfinite(flat).all():
                raise RuntimeError("the front model did not return a latent of the expected shape "
                                   "(this sherpa-onnx version may not pass the model output through)")
            audio.append(self.decode(flat.reshape(self.channels, -1)))
        samples = np.concatenate(audio) if audio else np.zeros(0, dtype=np.float32)
        return SimpleNamespace(samples=samples, sample_rate=self.sample_rate)


def load_decoder(path):
    """The int8 decoder on the NPU if the provider exists, else on the CPU. Returns (session, npu)."""
    import onnxruntime as ort
    npu = NPU_PROVIDER in ort.get_available_providers()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = ONNX_THREADS
    opts.log_severity_level = 3
    providers = [NPU_PROVIDER, "CPUExecutionProvider"] if npu else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), opts, providers=providers)
    return session, npu and session.get_providers()[0] == NPU_PROVIDER
