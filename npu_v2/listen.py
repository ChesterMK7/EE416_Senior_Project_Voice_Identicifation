"""
Listening for speech: wait until someone starts talking, return what they said.

listen_for_speech() opens the microphone and watches it with the voice-activity detector.
While nobody is talking it only remembers the last VAD_SPEECH_LEAD seconds (so nothing grows
while it waits). When speech starts, that lead-in (the quiet just before the first word) is
kept, and everything after it is recorded until the speaker has been quiet for
`end_silence` seconds. The result is: lead-in + the speech + a short tail. That is the clip
that gets tested or enrolled; nobody presses anything.

Time is counted in captured audio, not wall-clock. Audio arrives at 16 kHz (open_mic).
"""

import collections
import queue
import time

import numpy as np

import vad
from audio import open_mic
from config import (
    LISTEN_END_SILENCE_SECONDS,
    LISTEN_MAX_SECONDS,
    MIC_BLOCK_SECONDS,
    SAMPLE_RATE,
    VAD_SPEECH_LEAD,
    VAD_SPEECH_TAIL,
)


def listen_for_speech(
    max_wait=None,
    max_seconds=LISTEN_MAX_SECONDS,
    end_silence=LISTEN_END_SILENCE_SECONDS,
    min_speech=None,
    delay=0.0,
):
    """
    Wait for someone to talk and return their clip as 1-D float32 at 16 kHz, or None.

    max_wait     give up (return None) after this many seconds with no speech; None = wait forever
    max_seconds  an utterance is cut off this long after it started
    end_silence  this much quiet after speech ends the utterance
    min_speech   utterances with less speech than this many seconds (a click, a cough) are
                 dropped and listening carries on; None = return whatever was heard
    delay        wait this long before opening the microphone (a spoken prompt's echo)
    """
    if delay:
        time.sleep(delay)

    blocks = queue.Queue()
    try:
        mic = open_mic(blocks.put, MIC_BLOCK_SECONDS)  # 16 kHz blocks (mic_resample inside)
    except Exception as e:
        raise RuntimeError(f"Could not open microphone: {e}") from e

    def fresh():
        return vad.new_vad(max_seconds + 5), collections.deque(), 0.0

    detector, lead, lead_seconds = fresh()
    now = 0.0  # seconds of audio captured so far
    started = None  # `now` when speech was first detected in this utterance
    last_speech = 0.0
    clip = []

    with mic:
        while True:
            try:
                block = blocks.get(timeout=0.25)  # timeout keeps Ctrl+C responsive
            except queue.Empty:
                continue
            now += len(block) / SAMPLE_RATE
            detector.accept_waveform(block)
            speaking = detector.is_speech_detected()

            if started is None:
                if speaking:  # speech begins: keep the lead-in plus this block
                    started, last_speech = now, now
                    clip = list(lead) + [block]
                else:  # still waiting: remember only the last VAD_SPEECH_LEAD seconds
                    lead.append(block)
                    lead_seconds += len(block) / SAMPLE_RATE
                    while lead_seconds - len(lead[0]) / SAMPLE_RATE >= VAD_SPEECH_LEAD:
                        lead_seconds -= len(lead.popleft()) / SAMPLE_RATE
                    if max_wait is not None and now >= max_wait:
                        return None
                continue

            clip.append(block)
            if speaking:
                last_speech = now
            if now - last_speech < end_silence and now - started < max_seconds:
                continue

            # the utterance is over: cut the quiet after the last speech down to a short tail
            audio = np.concatenate(clip)
            keep = len(audio) - int(max(0.0, now - last_speech - VAD_SPEECH_TAIL) * SAMPLE_RATE)
            audio = audio[:keep]
            if min_speech is None or last_speech - started >= min_speech:
                return audio
            # too short to be a person talking: forget it and keep listening
            detector, lead, lead_seconds = fresh()
            started, clip = None, []
            if max_wait is not None and now >= max_wait:
                return None
