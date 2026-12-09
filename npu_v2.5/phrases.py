"""
What the system says: every sentence a person reads, and every line the voice speaks.

Change wording here; there are no sentences anywhere else.
"""

# The sentences a person reads aloud to enroll: (sentence, volume).
# Five short sentences, chosen for the people who will actually be enrolled (office staff,
# many with accents, few who enjoy this) rather than for a phonetics lab:
#   * everyday words only (each occurs at least once per ~100,000 words of English), no tongue
#     twisters, names or digits: a reader doesn't stumble, and the speech-to-text check doesn't
#     misfire on rare words. "seashells" (about once per 3 million words) and "misty" were the
#     old problem children.
#   * together they contain all 39 English phonemes (the old three missed /ae/, /ch/, /zh/),
#     so the voice is sampled across the whole sound inventory, not a subset.
#   * 12-14 words, roughly 4-5 s each: long enough for a stable embedding, short enough to say
#     in one breath. Five takes (~20-25 s of speech): published enrollment studies show most
#     of the gain arriving by 3-5 utterances, and more takes mostly cost patience.
#   * mixed sentence shapes (statement, question, list) so intonation varies too.
# The model is text-independent, so the *words* don't matter to accuracy; they only guide what
# the person says. Take 3 is the "louder" one: its sentence is about a noisy room, so raising
# your voice feels natural, and it covers speaking over background noise.
ENROLL_TAKES = [
    ("I usually take the bus into town, but today I think I'll walk.", "normal"),
    ("Excuse me, could you tell me where the nearest post office is?", "normal"),
    ("The noise outside made it very hard to hear the voice on the phone.", "loud"),
    ("Yesterday I bought fresh bread, green beans, and a little bit of cheese.", "normal"),
    ("We should just have a quick meeting after this very long call.", "normal"),
]

# Extra instruction for a take that isn't at normal volume: (printed under the sentence,
# added to what the helper says). Volumes not listed here (i.e. "normal") get none.
VOLUME_HINTS = {
    "loud": (
        "speak this one louder than normal conversation",
        "Say this one a little louder, as if you're talking over background noise.",
    ),
    "whisper": (
        "speak this one as a whisper",
        "Say this one in a whisper.",
    ),
}

# Everything that is spoken aloud (and, for the enrollment helper, also printed).
# {curly} parts are filled in by the code.
SAY = {
    # --- test mode: the phrase prompt and the verdict ---
    "please_say": "Please say: {phrase}",
    "try_again": "Please try again.",
    # No one-word sentences anywhere in here: the voice renders a lone word ("Allowed.", "Good.")
    # as a clipped blip, so every sentence has at least two words.
    "allowed": "Access granted. Welcome, {name}.",
    "listening": "I'm listening.",
    # Deliberately terse: the on-screen output says which check failed, but announcing that
    # to a room would tell an impostor whether it was their voice or their phrase that gave
    # them away.
    "not_allowed": "Not allowed.",
    # --- train --speak: the enrollment helper ---
    "welcome": (
        "Hello {name}. I'll help you set up your voice. "
        "I'll say a sentence and you repeat it in your normal voice. "
        "There are {total}, and it takes about two minutes."
    ),
    "sentence": "Sentence {number} of {total}.",
    "sentence_redo": "Let's redo sentence {number}.",
    "retry": "{advice} Let's try again. Please say: {phrase}",
    "one_more": "Good job. Just one more.",
    "more_to_go": "Thank you. {remaining} more to go.",
    "redo_intro": "One of those sounded different from the rest, so let's redo it.",
    "finished": "All done. Thank you, your voice is saved.",
    "finished_flagged": (
        "All done, and your voice is saved. A couple of recordings sounded different "
        "from the rest, so if it has trouble recognizing you later, run this setup "
        "again somewhere quiet."
    ),
    "not_enough": "I couldn't get enough clear recordings. Please try again somewhere quieter.",
    "keep_last": "That's fine, I'll keep the last one.",
    "skip": "I couldn't get a clear recording of that one, so we'll move on.",
    # hands-free enrollment: questions the person answers aloud. Answers are asked for as short
    # sentences, not single words: Whisper tiny.en mishears a lone "yes" / "no" ("NASA", "Nab") but
    # reliably hears "yes, that is right".
    "ask_name": "Hello, I'll help you set up your voice. Please say: my name is, and then your name.",
    # {name}, {phrase} and {advice} are spoken from their own cached clips joined to the fixed
    # parts (tts.template_pieces), so a new name only costs one short clip, never a whole line.
    "confirm_name": "I heard {name}. Is that right? Please say: yes, that is right. Or say: no, that is wrong.",
    "name_confirmed": "Thank you, {name}.",
    "say_yes_no": "Please say: yes, that is right. Or say: no, that is wrong.",
    "name_unclear": "I didn't catch your name. Please say it again.",
    "ask_name_again": "Okay, please say your name again.",
    "name_failed": "I couldn't get your name. Please start again and give it with the name option.",
    "overwrite": "I already have a voice for {name}. Do you want to replace it? Please say: yes, replace it. Or say: no, keep it.",
    "cancelled": "Okay, I've cancelled. Nothing was changed.",
    # what the helper says when a take can't be used
    "heard_nothing": "I didn't hear anything.",
    "too_quiet": "That was a bit quiet. Please speak up a little.",
    "too_loud": "That was too loud and distorted. Please move back from the microphone a little.",
    "words_unclear": "I didn't quite catch the words.",
}

# Sentences read aloud by `tune --record` to calibrate the NPU model (about 8 s each).
CALIB_SENTENCES = [
    "The weather this morning was cloudy, but it cleared up by lunchtime.",
    "Could you please send me the report before the meeting on Thursday?",
    "I have been working here for about three years now.",
    "My favorite part of the day is the walk home along the river.",
    "We need to order more paper, pens, and coffee for the office.",
    "Please close the door quietly when you leave the room.",
    "The train was late again, so I missed the first part of the call.",
    "She asked whether anyone had seen the keys to the van.",
    "It took longer than expected, but everything works properly now.",
    "Let me know if you have any questions about the schedule.",
    "The new printer on the second floor is much faster than the old one.",
    "I think we should start the project again from the beginning.",
    "Thank you very much for your help with the delivery this week.",
    "He walked across the car park and waited by the main entrance.",
    "Do you want to have lunch together or work through the afternoon?",
    "The instructions were clear, so the setup only took a few minutes.",
    "Remember to save your work before you shut down the computer.",
    "Our customers usually call in the morning, around nine or ten.",
    "I would like a glass of water and a small piece of cake.",
    "They moved the meeting to a bigger room because more people came.",
    "Nobody expected the rain, so most of us got completely soaked.",
    "Please speak clearly and keep a steady distance from the microphone.",
    "After the storm passed, the streets were quiet and the air felt fresh.",
    "We finished the inspection early and drove back before dark.",
    "She reads a few pages every night before she goes to sleep.",
    "The manager explained the new rules to the whole team on Monday.",
    "A small group stayed behind to clean up after the event.",
    "I can hear a strange noise coming from the back of the machine.",
    "Between you and me, the second option seems a lot safer.",
    "Just a quick reminder that the office closes early on Friday.",
]


# Counts are spoken as words (voices read numerals less predictably)
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def number_word(n):
    return NUMBER_WORDS.get(n, str(n))
