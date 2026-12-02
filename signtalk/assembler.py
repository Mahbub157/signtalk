"""Turn a stream of (label, confidence) predictions into letters and words.

The classifier labels a new window about ten times a second. Someone holding
the letter A for half a second therefore produces a run of "A, A, A, A, A"
predictions, with the odd wrong guess at the start and end of the movement.
The assembler cleans that up:

- It ignores predictions the classifier is unsure about (confidence floor).
- It commits a letter only after the same letter has been seen several times
  in a row, and commits it once no matter how long it is held (debouncing).
- It ends the word when no letter has been seen for a while (word timeout).

It works on plain labels, confidences and timestamps. It does not know which
sensor or model produced them.

Known limitation: a double letter (the two Ls in "BALL") is committed twice
only if the assembler sees STABLE_PREDICTIONS "no gesture" predictions
between the two, because a single long hold counts as one letter. On
synthetic data "BALL" came out right on 9 of 10 random seeds and as "BAL"
on the other. This has not been tested against real signing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Predictions with confidence below this value are treated as "no gesture".
# Confidence runs from 0 to 1. Raise it to reduce wrong letters; lower it if
# real letters are being missed.
CONFIDENCE_FLOOR = 0.6

# Debouncing. A letter is committed only after this many predictions in a row
# agree on it, and it is committed once however long it is held. To commit the
# same letter again, the hand must first show no gesture for this many
# predictions in a row. At about 10 predictions per second, 3 is about 0.3 s.
STABLE_PREDICTIONS = 3

# Word timeout. If no confident letter is seen for this many seconds, the
# current word is finished and the next letter starts a new word.
WORD_TIMEOUT_SECONDS = 1.0

# Labels that mean "the hand is not holding a letter right now".
NON_GESTURE_LABELS = frozenset({"TRANSITION"})


@dataclass(frozen=True)
class AssemblerEvent:
    """Something the assembler decided.

    kind is "letter" when a letter was committed (text is that letter) or
    "word" when a word was finished (text is the whole word).
    """

    kind: str
    text: str
    timestamp: float


@dataclass
class Assembler:
    """Feed it predictions one at a time with update(). It returns an event or None."""

    confidence_floor: float = CONFIDENCE_FLOOR
    stable_predictions: int = STABLE_PREDICTIONS
    word_timeout_seconds: float = WORD_TIMEOUT_SECONDS

    letters: list[str] = field(default_factory=list)
    _candidate: str | None = None
    _candidate_count: int = 0
    _held: str | None = None  # letter already committed and still being held
    _quiet_count: int = 0  # predictions in a row with no gesture
    _last_letter_time: float | None = None

    @property
    def current_word(self) -> str:
        """Letters committed so far in the word that is still open."""
        return "".join(self.letters)

    def update(self, label: str, confidence: float, timestamp: float) -> AssemblerEvent | None:
        """Take one prediction. Returns an event if a letter or word was completed."""
        is_gesture = label not in NON_GESTURE_LABELS and confidence >= self.confidence_floor

        if not is_gesture:
            self._candidate, self._candidate_count = None, 0
            self._quiet_count += 1
            if self._quiet_count >= self.stable_predictions:
                self._held = None  # hand has let go, so the same letter may come again
            return self.tick(timestamp)

        self._quiet_count = 0
        self._last_letter_time = timestamp
        if label == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate, self._candidate_count = label, 1

        if self._candidate_count >= self.stable_predictions and label != self._held:
            self._held = label
            self.letters.append(label)
            return AssemblerEvent("letter", label, timestamp)
        return None

    def tick(self, timestamp: float) -> AssemblerEvent | None:
        """Tell the assembler time has passed with nothing detected.

        Call this when no prediction is available (for example, no hand in
        view) so the word timeout can still fire.
        """
        if (
            self.letters
            and self._last_letter_time is not None
            and timestamp - self._last_letter_time >= self.word_timeout_seconds
        ):
            return self.flush(timestamp)
        return None

    def flush(self, timestamp: float = 0.0) -> AssemblerEvent | None:
        """Finish the current word now, if there is one."""
        if not self.letters:
            return None
        word = self.current_word
        self.letters.clear()
        self._candidate, self._candidate_count, self._held = None, 0, None
        return AssemblerEvent("word", word, timestamp)
