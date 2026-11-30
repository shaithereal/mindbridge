"""Learning which exercise helps, by trial and error (a contextual bandit).

For each feeling (anxiety, overwhelm, ...) and each reviewed exercise, the
bandit keeps two anonymous counts: how often it helped and how often it did
not. To choose, it draws a plausible success rate for every exercise from
those counts (Thompson sampling) and offers the highest draw. Exercises that
help get offered more; ones that don't get tried less, but never dropped
entirely, so the picture keeps updating.

Signals:
  helped     mood rated at least 1 point higher after the exercise than before
  not helped mood the same or lower, or the person said it isn't helping

Safety: it only ever chooses among the reviewed exercises in exercises.json,
and it plays no part in risk detection or crisis replies. It stores counts
only: no session ids, no message text.

The clinician-designed table in exercises.py is the starting point (a prior),
so on day one it behaves like the reviewed decision table.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import threading
from pathlib import Path

from app.schemas.exercise import Exercise
from app.services.exercises import PREFERENCE

PRIOR_BY_RANK = (3.0, 2.0, 1.0, 0.0, 0.0)  # pseudo-successes from the reviewed table
PROFILE_BONUS = {  # small nudges from the get-to-know answers (pending review)
    ("sleep", "poor"): "breathing",
    ("activity", "low"): "sensory_grounding",
    ("day", "study"): "thought_reframing",
    ("day", "work"): "grounding_5_4_3_2_1",
}


class ExerciseBandit:
    def __init__(self, exercises: list[Exercise], path: Path | None = None):
        self.exercises = exercises
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.counts: dict[str, dict[str, list[float]]] = {}
        if self.path and self.path.exists():
            self.counts = json.loads(self.path.read_text(encoding="utf-8")).get("counts", {})

    def _prior(self, emotion: str, ex: Exercise, profile: dict) -> float:
        order = PREFERENCE.get(emotion, PREFERENCE["neutral"])
        rank = order.index(ex.category) if ex.category in order else len(PRIOR_BY_RANK) - 1
        bonus = sum(1.0 for (k, v), cat in PROFILE_BONUS.items()
                    if profile.get(k) == v and cat == ex.category)
        return PRIOR_BY_RANK[min(rank, len(PRIOR_BY_RANK) - 1)] + bonus

    def choose(self, emotion: str, profile: dict, exclude: set[str],
               rng: random.Random | None = None) -> Exercise | None:
        rng = rng or random.Random()
        best, best_draw = None, -1.0
        for ex in self.exercises:
            if ex.id in exclude:
                continue
            helped, not_helped = self.counts.get(emotion, {}).get(ex.id, [0.0, 0.0])
            draw = rng.betavariate(1.0 + self._prior(emotion, ex, profile) + helped, 1.0 + not_helped)
            if draw > best_draw:
                best, best_draw = ex, draw
        return best

    def record(self, emotion: str, exercise_id: str, helped: bool) -> None:
        if exercise_id not in {e.id for e in self.exercises}:
            return
        with self._lock:
            cell = self.counts.setdefault(emotion, {}).setdefault(exercise_id, [0.0, 0.0])
            cell[0 if helped else 1] += 1
            self._save()

    def success_rate(self, emotion: str, exercise_id: str) -> tuple[float, int]:
        helped, not_helped = self.counts.get(emotion, {}).get(exercise_id, [0.0, 0.0])
        n = int(helped + not_helped)
        return (helped / n if n else 0.0), n

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"counts": self.counts}, f, indent=1)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
