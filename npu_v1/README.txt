Replacement files for the voice_id folder (keep your own run.sh).

  voice_id.py       single file
  setup.sh          venv, packages, model downloads
  requirements.txt

Models (all ONNX):
  speaker id   WeSpeaker VoxCeleb ResNet34-LM  -> int8 on the NPU (CPU float if no NPU)
  speech->text Whisper tiny.en int8   (--stt-model base.en / small.en for more accuracy)
  text->speech Piper en_US-amy-low
  voice detect Silero VAD (hands-free listening in `train --speak`)

On the board:
  ./setup.sh
  python voice_id.py train --name NAME --speak   # first run tunes the NPU model by itself
  python voice_id.py test [--phrase "..."] [--speak]
  python voice_id.py bench                       # CPU vs NPU speed
  python voice_id.py tune [--record 30]          # re-tune, or add more people's voices

Old ReDimNet profiles are not compatible: re-enroll everyone (and again if the model
changes between CPU and NPU: those profiles are kept separate).
