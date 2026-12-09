# voice_id on the STM32MP257F: estimated speeds and example output

Read this first. **The numbers in the example output are an estimate, not a measurement on a board.**
I don't have the board. What is real and what is estimated:

* **Real:** the program, the models (WeSpeaker speaker model, Whisper tiny.en int8, Piper "amy-low", Silero VAD),
  every score, transcript, threshold and ALLOWED / NOT ALLOWED decision below. These came from running this exact
  code with the real models on a PC. The "people" are synthetic: one Piper voice, pitch-shifted to make Maria
  (x1.0), Sam (x0.8) and an intruder, Lee (x1.25). Real people will score differently.
* **Estimated:** every time. The run used a virtual clock: each heavy step cost the estimated board time from the
  table below (listening and speaking ran in real time), and everything else ran at 10x the PC's speed.
* **Edited:** (1) the speaker-model loading lines are rewritten to what the NPU path prints (`int8, NPU`,
  `VSINPUExecutionProvider`, `Fixed input: 300 frames`), because I can't run the NPU here; (2) the install path is
  shown as `/home/root/voice_id`. Nothing else was changed.

**Replace my estimates with real numbers:** run `python voice_id.py bench` on the board. It prints the speaker model
on CPU and NPU, features, VAD, Piper and Whisper, one line each.

## Speed estimates (2x Cortex-A35 @ 1.5 GHz, 1.35 TOPS NPU)

Measured on a PC core (Xeon 2.8 GHz with AVX-512/AMX, so it is much faster than an A35 at dense maths), then
scaled. Expect to be off by up to about 2x either way.

| Step | Measured on the PC | STM32MP257F estimate (range) | How I got it |
|---|---|---|---|
| Speaker model, one 3 s window | 87 ms (float, CPU) | **NPU int8: ~200 ms** (120-350 ms) | 13.6 GOPs per window (counted from the model file: 6.81 G multiply-adds, 36 conv layers); about 5% of the NPU's peak, including overhead |
| same, if it fell back to the CPU | | ~1.3 s (0.9-2.2 s) | fp32 maths about 15x slower on an A35 than on this PC |
| Embed one 4-5 s clip | ~190 ms | **~0.45 s** (2 windows + features) | clips longer than 3 s are split into 300-frame windows |
| Whisper tiny.en int8 | 0.59 s (2 s clip), 1.14 s (8 s clip) | **~3.5 s** (2.4-5.9 s) for 2 s, ~6.8 s (4.6-11 s) for 8 s | PC time x6 (4-10x) for int8 on two A35 cores |
| Piper amy-low, speaking | 0.12x real time | **~1.8x real time** (1.2-3x): a 2 s sentence takes ~3.6 s to generate, then 2 s to play | PC time x15 (fp32) |
| Silero VAD | 0.41 ms per 100 ms of audio | ~4 ms per 100 ms (under 5% of one core) | x10 |
| Features, quality check, scoring, learning | 2-10 ms | 20-100 ms | x10 |
| Model loads | Whisper 0.54 s, Piper 1.28 s, speaker 0.12 s | ~4 s, ~13 s, ~5 s (the NPU graph build is a guess) | |
| Load one profile (100 samples, 760 KiB) | 47 ms | 0.3-0.5 s | x10 |
| Write one profile after a learned clip | 5 ms | 50-200 ms (eMMC / SD) | |

## What that means in practice

* **A test clip is decided about 3.7 s after the person stops talking**, plus the 1 s end-of-speech wait. Almost
  all of that is Whisper (3.5 s); the speaker model is 0.2 s. Without `--phrase` you can use `--no-transcript`:
  the decision is then ready in about 0.3 s.
* **Speaking the verdict takes 5-9 s** (generate, then play). The decision line prints first, so a door lock does
  not have to wait for it.
* **`train --speak` takes about 7 minutes**, not the "about two minutes" the guide says. About two thirds of it is
  the guide talking, and about 60% of that is Piper generating audio rather than playing it (roughly 44% of the
  whole enrollment). Startup is about 25 s (the models load once).
* **Cheap ways to cut that (not built):** keep the fixed spoken lines (the verdicts, "Please say...") pre-generated
  so only playback is paid; use short tones for verdicts; use `--no-transcript` when there is no phrase.

## Example 1: `python voice_id.py train --speak`

No `--name`: the name and the confirmation are spoken. Nothing is typed.

```
14:32:06.093 +  1.076s  Loading speech-to-text model (whisper tiny.en, int8)...
14:32:10.018 +  3.925s  Speech model loaded.
14:32:10.020 +  0.001s  Loading text-to-speech voice (vits-piper-en_US-amy-low)...
14:32:22.703 + 12.683s  Voice loaded.
14:32:23.323 +  0.620s  Loading speaker embedding model (WeSpeaker resnet34-lm, int8, NPU; features: numpy)...
14:32:28.319 +  4.996s  Active providers: VSINPUExecutionProvider, CPUExecutionProvider
14:32:28.319 +  0.000s  Fixed input: 300 frames (~3.0 s); longer clips are split into overlapping chunks.
14:32:28.319 +  0.000s  Model loaded.
14:32:28.320 +  0.001s    Guide: Hello. I'll help you set up your voice. Please say: my name is, and then your name.
14:33:06.351 + 38.031s    Heard: 'My name is Maria.' [spoke 27.34 s, listened 6.99 s, transcribed 3.70 s]
14:33:06.352 +  0.001s    Guide: I heard Maria. Is that right? Please say: yes, that is right. Or say: no, that is wrong.
14:33:43.931 + 37.579s    Heard: 'Yes, that is right.' [spoke 27.16 s, listened 6.72 s, transcribed 3.70 s]

14:33:43.936 +  0.004s  Enrolling 'Maria'. 5 short sentences to say.

14:33:43.936 +  0.000s    Guide: Hello Maria. I'll help you set up your voice. I'll say a sentence and you repeat it in your normal voice. There are five, and it takes about two minutes.
14:34:24.415 + 40.479s  Recording 1/5 (volume: normal):
14:34:24.416 +  0.001s    "I usually take the bus into town, but today I think I'll walk."
14:34:24.416 +  0.000s    Guide: Sentence one of five. Please say: I usually take the bus into town, but today I think I'll walk.
14:35:09.525 + 45.108s    Heard: "I usually take the bus into town but today I think I'll walk." (match 1.00, needs >= 0.50) [spoke 28.01 s, listened 12.04 s, transcribed 5.05 s]
14:35:09.526 +  0.001s    Captured (4.90s)

14:35:09.985 +  0.459s    Guide: Thank you. Four more to go.
14:35:20.263 + 10.278s  Recording 2/5 (volume: normal):
14:35:20.265 +  0.002s    "Excuse me, could you tell me where the nearest post office is?"
14:35:20.266 +  0.001s    Guide: Sentence two of five. Please say: Excuse me, could you tell me where the nearest post office is?
14:36:02.583 + 42.317s    Heard: 'Excuse me, could you tell me where the nearest post office is?' (match 1.00, needs >= 0.50) [spoke 25.88 s, listened 11.45 s, transcribed 4.94 s]
14:36:02.584 +  0.001s    Captured (4.70s)

14:36:03.041 +  0.457s    Guide: Thank you. Three more to go.
14:36:12.955 +  9.914s  Recording 3/5 (volume: loud):
14:36:12.957 +  0.002s    "The noise outside made it very hard to hear the voice on the phone."
14:36:12.957 +  0.000s    (speak this one louder than normal conversation)
14:36:12.958 +  0.000s    Guide: Sentence three of five. Say this one a little louder, as if you're talking over background noise. Please say: The noise outside made it very hard to hear the voice on the phone.
14:37:12.803 + 59.845s    Heard: 'The noise outside made it very hard to hear the voice on the phone.' (match 1.00, needs >= 0.50) [spoke 42.93 s, listened 11.86 s, transcribed 5.05 s]
14:37:12.804 +  0.001s    Captured (4.90s)

14:37:13.263 +  0.459s    Guide: Thank you. Two more to go.
14:37:22.701 +  9.438s  Recording 4/5 (volume: normal):
14:37:22.704 +  0.003s    "Yesterday I bought fresh bread, green beans, and a little bit of cheese."
14:37:22.704 +  0.000s    Guide: Sentence four of five. Please say: Yesterday I bought fresh bread, green beans, and a little bit of cheese.
14:38:09.774 + 47.070s    Heard: 'Yesterday I bought fresh bread, green beans and a little bit of cheese.' (match 1.00, needs >= 0.50) [spoke 28.04 s, listened 13.66 s, transcribed 5.37 s]
14:38:09.775 +  0.001s    Captured (5.50s)

14:38:10.441 +  0.666s    Guide: Good. Just one more.
14:38:18.473 +  8.031s  Recording 5/5 (volume: normal):
14:38:18.474 +  0.001s    "We should just have a quick meeting after this very long call."
14:38:18.474 +  0.000s    Guide: Sentence five of five. Please say: We should just have a quick meeting after this very long call.
14:39:00.799 + 42.325s    Heard: 'We should just have a quick meeting after this very long call.' (match 1.00, needs >= 0.50) [spoke 26.38 s, listened 11.05 s, transcribed 4.88 s]
14:39:00.800 +  0.001s    Captured (4.60s)


============================================================
Enrolled: Maria
Samples: 5
Mean enrollment similarity: 0.7248
Profile: /home/root/voice_id/voice_profiles/Maria.json
Took: 415.48 s in total (model loading and your speaking included)
============================================================

14:39:01.294 +  0.494s    Guide: All done. Thank you, your voice is saved.
```

## Example 2: `python voice_id.py test --speak --phrase "open sesame"`: approved

Maria says "open sesame". Recognized, right phrase: ALLOWED. (The `profile:` line says why this clip was not
folded into her profile: it was a one-second clip, a little less like her enrolled takes than the learning gate
wants.)

```
14:32:05.662 +  0.661s  Loading speech-to-text model (whisper tiny.en, int8)...
14:32:09.532 +  3.870s  Speech model loaded.
14:32:09.592 +  0.060s  speech-to-text model: 4.00 s
14:32:09.592 +  0.001s  Loading text-to-speech voice (vits-piper-en_US-amy-low)...
14:32:22.319 + 12.727s  Voice loaded.
14:32:22.593 +  0.273s  text-to-speech voice: 13.00 s
14:32:22.893 +  0.301s  voice-activity detector: 300 ms
14:32:22.900 +  0.007s  Loading speaker embedding model (WeSpeaker resnet34-lm, int8, NPU; features: numpy)...
14:32:27.892 +  4.992s  Active providers: VSINPUExecutionProvider, CPUExecutionProvider
14:32:27.892 +  0.000s  Fixed input: 300 frames (~3.0 s); longer clips are split into overlapping chunks.
14:32:27.892 +  0.000s  Model loaded.
14:32:27.893 +  0.001s  speaker model: 5.00 s
14:32:28.179 +  0.286s  profiles in RAM: 2 people, 10 samples in 200 fixed slots, arrays 204.7 KiB, python total 209.4 KiB, process +12.0 KiB; disk reads 2, writes 0; loaded in 285 ms
14:32:28.251 +  0.072s  threshold calibration: 71 ms
14:32:28.252 +  0.001s  threshold 0.248 (self-calibrated from enrollment data, estimated EER 0.0%: a starting point, not a validated production threshold)
14:32:28.252 +  0.000s  enrolled: Maria, Sam
14:32:28.252 +  0.000s  Please say: "open sesame"
14:32:37.384 +  9.132s  Listening...
time:         14:32:51.290 (clip 2.0 s)
quality:      OK (rms 0.048 >= 0.003, snr 38.0 dB >= 8.0)
speaker:      Maria
similarity:   0.768 >= 0.248 PASS   (centroid 0.762, best take 0.772)
confidence:   99.9%
text:         "Open Sesame"
phrase:       1.00 >= 0.75 MATCH
profile:      not updated (similarity to enrolled voice 0.762 < 0.783 needed)
timing:       listened 10.19 s, quality 10 ms, embed 224 ms, score 2 ms, transcribe 3.48 s, learn 3 ms, total 3.72 s
decision:     ALLOWED (Maria)

14:33:00.234 + 22.850s  spoke the verdict: 8.94 s
```

## Example 3: recognized, but not approved

The same session, next clip. Maria says "open the garage door": the voice is Maria's (0.783), the words are
wrong (0.33 against 0.75 needed), so NOT ALLOWED.

```
14:33:00.235 +  0.001s  Please say: "open sesame"
14:33:07.854 +  7.619s  Listening...
time:         14:33:20.880 (clip 2.4 s)
quality:      OK (rms 0.065 >= 0.003, snr 40.6 dB >= 8.0)
speaker:      Maria
similarity:   0.783 >= 0.248 PASS   (centroid 0.788, best take 0.780)
confidence:   99.7%
text:         "Open the garage door."
phrase:       0.33 < 0.75 MISMATCH
timing:       listened 9.09 s, quality 10 ms, embed 229 ms, score 2 ms, transcribe 3.70 s, total 3.94 s
decision:     NOT ALLOWED (phrase did not match)

14:33:25.978 + 18.125s  spoke the verdict: 5.10 s
```

## Example 4: not recognized

The next clip: Lee, a voice nobody enrolled, says the right phrase. The words match, the voice does not.

```
14:33:25.980 +  0.001s  Please say: "open sesame"
14:33:34.012 +  8.032s  Listening...
time:         14:33:48.924 (clip 1.8 s)
quality:      OK (rms 0.048 >= 0.003, snr 38.0 dB >= 8.0)
speaker:      none (closest: Maria)
similarity:   0.236 < 0.248 FAIL   (centroid 0.228, best take 0.242)
confidence:   73.4%
text:         "Open Sesame"
phrase:       1.00 >= 0.75 MATCH
timing:       listened 11.31 s, quality 8 ms, embed 222 ms, score 2 ms, transcribe 3.37 s, total 3.60 s
decision:     NOT ALLOWED (speaker not recognized)

14:33:53.701 + 19.689s  spoke the verdict: 4.77 s
```

Then nobody speaks and Ctrl+C is pressed:

```
14:33:53.702 +  0.001s  Please say: "open sesame"
14:34:01.156 +  7.454s  Listening...
14:34:01.158 +  0.001s  Stopped listening.
14:34:01.158 +  0.001s  profiles RAM at exit: arrays 204.7 KiB (unchanged since load); disk reads 2, writes 0
```

Look at the margin in example 4: the intruder scored 0.236 and the accept threshold is 0.248, while Maria scores
about 0.77. The enrollment data here has genuine scores of 0.779-0.907 and impostor scores of 0.103-0.248, and the
self-calibrated threshold is 0.248: exactly the highest impostor score it saw, at the bottom of the gap. Another
intruder who scored 0.26 would be let in. The middle of the gap is 0.514, which would leave a wide margin on both
sides. (This is with two enrolled people and synthetic voices; real data will differ, but any time the enrollment
scores separate cleanly, the threshold lands at the bottom edge.)

## Notes

* Tested with `sherpa-onnx` 1.13.8. The newly released 2.0.0 loaded the Piper voice but produced no audio for it;
  the program now checks this at start-up and warns. Use `pip install "sherpa-onnx<2"`.
* Whisper tiny.en misheard single spoken words ("Yes." came back as "NASA"), so the guide asks for short
  sentences ("yes, that is right"). It also repeats a very short phrase ("Open Sesame Open Sesame ...");
  the program collapses that to one copy.
