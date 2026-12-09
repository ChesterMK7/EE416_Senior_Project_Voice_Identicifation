"""
int8 versions of the speech models (the speaker model is done by retrain.py, with calibration).

    quantize_tts()   Piper voice -> float front (CPU) + int8 HiFi-GAN decoder for the NPU (tts_split.py)
    quantize_vad()   fetch Silero's own int8 file (nothing to calibrate)
    quantize_stt()   Citrinet CTC -> fixed-shape static int8 for the NPU (Whisper stays as it was:
        already int8, but its decoder can't run on an NPU)

tts.py and vad.py pick the int8 files up by themselves (config.USE_NPU_TTS / USE_INT8_VAD).
"""

import numpy as np

from config import MODEL_DIR, SAMPLE_RATE, TTS_MODEL, TTS_SPEAKER_ID, TTS_SPEED
from timing import log


def quantize_vad():
    import vad
    vad.fetch_model()
    print(f"VAD: using {vad.VAD_PATH.name} ({vad.VAD_PATH.stat().st_size / 1e6:.2f} MB)")


def _split_voice(src, front_out, dec_out, frames):
    """
    Cut a Piper voice just before its HiFi-GAN decoder (`/dec/...` nodes). The front keeps the
    voice's inputs and ends at the latent; the decoder gets a fixed [1, channels, frames] input.
    Returns the latent's channel count. Raises RuntimeError if the graph isn't shaped as expected.
    """
    import onnx
    import onnx.utils
    from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed

    model = onnx.load(str(src))
    g = model.graph
    inits = {i.name for i in g.initializer}
    produced = {o: n for n in g.node for o in n.output}
    dec = [n for n in g.node if n.name.startswith("/dec/")]
    inside = {o for n in dec for o in n.output}
    entering = {i for n in dec for i in n.input
                if i and i not in inside and i not in inits and produced.get(i) is not None
                and produced[i].op_type != "Constant"}
    leaving = {i for n in g.node if not n.name.startswith("/dec/") for i in n.input if i in inside}
    if len(dec) < 10 or len(entering) != 1 or len(leaving) != 1:
        raise RuntimeError("this voice's graph has no single clean cut before its decoder "
                           f"(decoder nodes: {len(dec)}, cut tensors in/out: {len(entering)}/{len(leaving)})")
    (z_name,), (y_name,) = entering, leaving
    inputs = [i.name for i in g.input]

    onnx.utils.extract_model(str(src), str(front_out), inputs, [z_name])
    front = onnx.load(str(front_out))
    for prop in model.metadata_props:  # sherpa-onnx reads the sample rate etc. from here
        entry = front.metadata_props.add()
        entry.key, entry.value = prop.key, prop.value
    onnx.save(front, str(front_out))

    onnx.utils.extract_model(str(src), str(dec_out), [z_name], [y_name])
    d = onnx.load(str(dec_out))
    dims = d.graph.input[0].type.tensor_type.shape.dim
    channels = dims[1].dim_value
    for dim, value in zip((dims[0], dims[2]), (1, frames)):
        if dim.dim_param:
            make_dim_param_fixed(d.graph, dim.dim_param, value)
        else:
            dim.dim_value = value
    for o in d.graph.output:
        del o.type.tensor_type.shape.dim[:]
    del d.graph.value_info[:]
    onnx.save(onnx.shape_inference.infer_shapes(d), str(dec_out))
    return channels, z_name


def _tts_float_nodes(decoder_path):
    """
    Names of the decoder nodes that must stay float so that only config.TTS_INT8_STAGES are int8,
    plus forcing ConvTranspose nodes to stay float to avoid NPU fallback fragmentation issues.
    """
    import re
    import onnx
    from config import TTS_INT8_STAGES

    model = onnx.load(str(decoder_path))
    names = [n.name for n in model.graph.node]
    
    # Identify ConvTranspose nodes to keep them float
    conv_transpose_nodes = {n.name for n in model.graph.node if n.op_type == "ConvTranspose"}

    if TTS_INT8_STAGES == "all":
        keep = set(names)
    else:
        ups = {int(m.group(1)) for n in names if (m := re.search(r"/dec/ups\.(\d+)/", n))}
        blocks = {int(m.group(1)) for n in names if (m := re.search(r"/dec/resblocks\.(\d+)/", n))}
        per_stage = max(1, len(blocks) // max(1, len(ups)))
        keep = set()
        for n in names:
            if m := re.search(r"/dec/ups\.(\d+)/", n):
                stage = int(m.group(1))
            elif m := re.search(r"/dec/resblocks\.(\d+)/", n):
                stage = int(m.group(1)) // per_stage
            else:
                continue
            if stage in TTS_INT8_STAGES:
                keep.add(n)
        if not keep:
            raise RuntimeError(f"TTS_INT8_STAGES {TTS_INT8_STAGES} matches nothing in this voice's decoder "
                               f"({len(ups)} upsampling stages)")

    # Exclude ConvTranspose from int8 quantization by adding them to the float keep-out list
    float_nodes = [n for n in names if n not in keep or n in conv_transpose_nodes]
    return float_nodes


def quantize_tts():
    """
    Piper -> front (float, CPU) + HiFi-GAN decoder as a fixed-window int8 model (NPU).
    Calibrated on the voice's own latents for phrases.CALIB_SENTENCES, so it needs no microphone.
    Also writes tts_float.wav / tts_int8.wav next to the voice so you can listen to the difference.
    """
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                             QuantFormat, QuantType, quantize_static)
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError as e:
        raise RuntimeError(f"int8 voice needs onnx and onnxruntime's quantization tools ({e})") from e
    import wave

    import tts
    import tts_split
    from config import TTS_CALIB_WINDOWS, TTS_DEC_CONTEXT, TTS_DEC_FRAMES, TTS_INT8_STAGES
    from phrases import CALIB_SENTENCES
    from sherpa import get_sherpa

    tts.build().close()  # makes sure the voice is downloaded
    folder = MODEL_DIR / "piper" / TTS_MODEL
    src = sorted(f for f in folder.glob("*.onnx") if f.name.count(".") == 1)[0]
    front_file, dec_file = tts_split.front_path(src), tts_split.dec_path(src)
    dec_float = dec_file.with_name(src.stem + ".dec_float.onnx")
    dec_simple = dec_file.with_name(src.stem + ".dec_simple.onnx")

    log("Splitting the voice into front + decoder...")
    channels, z_name = _split_voice(src, front_file, dec_float, TTS_DEC_FRAMES)
    quant_pre_process(str(dec_float), str(dec_simple), skip_symbolic_shape=True)

    sherpa_onnx = get_sherpa()
    front = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(front_file), tokens=str(folder / "tokens.txt"),
            data_dir=str(folder / "espeak-ng-data")),
        num_threads=2, provider="cpu")))

    def latent(text):
        flat = np.asarray(front.generate(text, sid=TTS_SPEAKER_ID, speed=TTS_SPEED).samples, dtype=np.float32)
        if flat.size == 0 or flat.size % channels:
            raise RuntimeError("this sherpa-onnx did not pass the front model's output through "
                               f"(got {flat.size} values, expected a multiple of {channels})")
        return flat.reshape(channels, -1)

    sentences = list(CALIB_SENTENCES)
    half = max(1, len(sentences) // 2)
    windows = [w for t in sentences[:half] for w in tts_split.windows_of(latent(t))]
    held_out = [latent(t) for t in sentences[half:half + 6]] or [latent(sentences[0])]
    step = max(1, len(windows) // TTS_CALIB_WINDOWS)
    windows = windows[::step][:TTS_CALIB_WINDOWS]
    print(f"TTS: {len(windows)} calibration windows from {half} sentences")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.i = 0

        def get_next(self):
            if self.i >= len(windows):
                return None
            self.i += 1
            return {z_name: windows[self.i - 1][np.newaxis]}

        def rewind(self):
            self.i = 0

    float_nodes = _tts_float_nodes(dec_simple)
    log(f"Quantizing the decoder to int8 (stages {TTS_INT8_STAGES}; {len(float_nodes)} nodes stay float)...")
    quantize_static(str(dec_simple), str(dec_file), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=False, calibrate_method=CalibrationMethod.MinMax,
                    nodes_to_exclude=float_nodes)
    print(f"TTS: decoder {dec_float.stat().st_size / 1e6:.1f} MB -> {dec_file.stat().st_size / 1e6:.1f} MB")

    rate = int(front.sample_rate)
    engines = {}
    for label, path in (("float", dec_simple), ("int8", dec_file)):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        engines[label] = tts_split.SplitEngine(front, session, rate, False)
    snr = []
    for z in held_out:
        ref, q = engines["float"].decode(z), engines["int8"].decode(z)
        snr.append(10 * np.log10(np.sum(ref**2) / (np.sum((ref - q) ** 2) + 1e-12)))
    print(f"TTS: int8 vs float decoder on {len(snr)} unseen sentences: SNR mean {np.mean(snr):.1f} dB, "
          f"min {np.min(snr):.1f} dB (a rough guide only: listen to the two WAVs below)")

    text = "Open sesame. This is a test of the voice."
    for label, engine in engines.items():
        audio = engine.generate(text).samples
        with wave.open(str(folder / f"tts_{label}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    print(f"TTS: listen to {folder / 'tts_float.wav'} and {folder / 'tts_int8.wav'}. "
          f"If the int8 one is too noisy set USE_NPU_TTS = False in config.py.")
    for tmp in (dec_float, dec_simple):
        tmp.unlink(missing_ok=True)
    return dec_file


def quantize_stt(args=None):
    """
    Citrinet CTC -> fixed-shape static int8 (QDQ, per-tensor) for the NPU, calibrated on the
    WAVs in the calibration folder (the same recordings the speaker model uses).
    Needs `onnx` and onnxruntime's quantization tools.
    """
    from pathlib import Path

    try:
        import onnx
        from onnx import numpy_helper
        from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed
        import onnxruntime as ort
        from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                             QuantFormat, QuantType, quantize_static)
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError as e:
        raise RuntimeError(f"STT int8 needs 'onnx' and onnxruntime's quantization tools ({e})") from e
    import stt_ctc
    from audio import read_wav
    from config import BASE_DIR, CTC_FRAMES
    from nemo_features import features

    name = "citrinet-512"
    calib_dir = Path(getattr(args, "calib_dir", None) or BASE_DIR / "calibration")
    wavs = sorted(calib_dir.rglob("*.wav")) if calib_dir.exists() else []
    if not wavs:
        raise RuntimeError(f"No calibration speech in {calib_dir}. Run `tune --models stt --record 30` "
                           f"(or `tune --record 30`) first.")
    src = stt_ctc.fetch_float_model(name)
    out = stt_ctc.npu_model_path(name)
    folder = src.parent

    # 1. fixed input [1, 80, CTC_FRAMES]; `length` becomes a constant so the masking folds away
    model = onnx.load(str(src))
    g = model.graph
    dims = g.input[0].type.tensor_type.shape.dim
    for dim, value in zip((dims[0], dims[2]), (1, CTC_FRAMES)):
        if dim.dim_param:
            make_dim_param_fixed(g, dim.dim_param, value)
        else:
            dim.dim_value = value
    g.input.remove([i for i in g.input if i.name == "length"][0])
    g.initializer.append(numpy_helper.from_array(np.array([CTC_FRAMES], np.int64), "length"))
    del g.value_info[:]
    # the length masks, ReduceSum and LogSoftmax the NPU can't run split the graph into 47 pieces;
    # with a fixed length they reduce to a plain average over time (see ctc_graph.py)
    import ctc_graph
    stats = ctc_graph.simplify(model)
    print(f"STT: simplified the graph for the NPU: {stats['pools']} pooling blocks rewritten, "
          f"LogSoftmax {'removed' if stats['logsoftmax'] else 'not found'}, "
          f"{stats['nodes'][0]} -> {stats['nodes'][1]} nodes")
    fixed, simple = folder / "model_fixed.onnx", folder / "model_simple.onnx"
    onnx.save(onnx.shape_inference.infer_shapes(model), str(fixed))
    quant_pre_process(str(fixed), str(simple), skip_symbolic_shape=False)

    # 2. calibration windows: each WAV (cut like transcribe() would) as model input
    windows = []
    for w in wavs:
        try:
            audio = read_wav(w)
        except Exception as e:
            print(f"  skipping {w.name}: {e}")
            continue
        windows.extend(features(p, CTC_FRAMES) for p in stt_ctc.split_clip(audio, CTC_FRAMES * 160 - 1))
        if len(windows) >= 300:
            break
    print(f"STT: {len(windows)} calibration windows from {len(wavs)} files")
    if len(windows) < 20:
        print("STT: WARNING: under 20 windows; record more with `tune --models stt --record 30`.")
    session = ort.InferenceSession(str(simple), providers=["CPUExecutionProvider"])

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.i = 0

        def get_next(self):
            if self.i >= len(windows):
                return None
            self.i += 1
            return {"audio_signal": windows[self.i - 1][np.newaxis]}

        def rewind(self):
            self.i = 0

    log("Quantizing speech-to-text to int8 (a few minutes)...")
    quantize_static(str(simple), str(out), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=False, calibrate_method=CalibrationMethod.MinMax)
    print(f"STT: wrote {out.name} ({out.stat().st_size / 1e6:.1f} MB)")

    # 3. do the int8 transcripts agree with the float model's?
    import stt_ctc as sc
    tokens = [ln.rsplit(" ", 1)[0] for ln in (folder / "tokens.txt").read_text(encoding="utf8").splitlines()]
    f_model = sc.CtcSpeechToText(session, tokens, False)
    q_model = sc.CtcSpeechToText(ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]), tokens, False)
    same = total = 0
    for w in wavs[:30]:
        audio = read_wav(w)
        total += 1
        same += f_model.transcribe(audio) == q_model.transcribe(audio)
    print(f"STT: int8 transcript identical to float on {same} of {total} clips "
          f"(differences are usually one word; check with `test`)")
    for tmp in (fixed, simple):
        tmp.unlink(missing_ok=True)
    print(f"STT: use it with --stt-model {name}")
    return out


def run_quantize(models, args=None):
    """`models` is a set of 'tts', 'vad', 'stt'. Returns an exit code."""
    code = 0
    if "stt" in models:
        try:
            quantize_stt(args)
        except RuntimeError as e:
            print(f"STT: {e}")
            code = 1
    if "vad" in models:
        try:
            quantize_vad()
        except RuntimeError as e:
            print(f"VAD: {e}")
            code = 1
    if "tts" in models:
        try:
            quantize_tts()
        except RuntimeError as e:
            print(f"TTS: {e}")
            code = 1
    return code
