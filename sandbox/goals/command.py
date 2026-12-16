"""Typed commands -> steps the car carries out one after the other (EXPERIMENTS #23).

    "go to the red backpack, wait 3 seconds, then come back"
    "follow the person"        "drive forward 2 metres then find the blue box"

Deliberately small: a handful of verbs, and everything after the verb is the object's description, handed as it is to the
open-vocabulary detector (OWLv2 on real pictures). So the car can be sent to things nobody trained it for, and a command it
doesn't understand is refused instead of guessed. Driving is the same agent as always: search, own map, MPC, safety brake.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


NUMBER = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "half": 0.5}
_NUM = r"(?P<n>\d+(?:\.\d+)?|" + "|".join(NUMBER) + r")"
_THING = r"(?:the |a |an |my |that |this )?(?P<what>.+)"
RULES = [  # first match wins
    ("return", r"(?:(?:come|go|drive|head|get) (?:back|home)|return)(?: (?:to (?:me|start|the start|base|where you (?:started|were))|here|home))?"),
    ("wait", r"(?:wait|stop|pause|stay)(?: there)?(?: for)? " + _NUM + r" ?(?:s|sec|secs|second|seconds)"),
    ("back", r"(?:drive |go |move )?(?:back|backward|backwards|reverse)(?: up)? (?:by )?" + _NUM + r" ?(?:m|meter|meters|metre|metres)"),
    ("forward", r"(?:drive |go |move )?(?:straight|forward|forwards|ahead)(?: ahead)? (?:by )?" + _NUM + r" ?(?:m|meter|meters|metre|metres)"),
    ("follow", r"(?:follow|chase|stay with|come with) " + _THING),
    ("find", r"(?:go|drive|head|navigate|get|move) (?:over )?(?:to|towards|toward|near) " + _THING),
    ("find", r"(?:find|look for|search for|locate|visit|deliver (?:it |this )?to|take (?:it|this) to|bring (?:it|this) to) " + _THING),
]


@dataclass
class Step:
    kind: str  # find / follow / return / wait / forward / back
    what: str = ""
    amount: float = 0.0


def parse(text: str) -> list[Step]:
    """Raises ValueError, naming the part that isn't understood."""
    clean = re.sub(r"\s+", " ", text.strip().lower()).strip(" .!")
    clean = re.sub(r"^(?:please|car|hey car|ok car)[ ,]+", "", clean)
    parts = [p.strip(" ,.") for p in re.split(r",? and then | then |, ?then |; ?|, (?:and )?| and (?=(?:" + _VERBS + r")\b)", clean)]
    steps = []
    for p in (p for p in parts if p):
        for kind, rule in RULES:
            m = re.fullmatch(rule, re.sub(r"^(?:then|and|please) ", "", p))
            if m:
                g = m.groupdict()
                n = g.get("n")
                steps.append(Step(kind, g.get("what") or "", float(NUMBER.get(n, n)) if n else 0.0))
                break
        else:
            raise ValueError(f"I don't understand {p!r}. Try: go to the <thing>, follow the <thing>, come back, "
                             "wait N seconds, forward / back N metres; join them with 'then'.")
    if not steps:
        raise ValueError("empty command")
    return steps


_VERBS = "go|drive|head|navigate|get|move|find|look|search|follow|chase|come|return|wait|stop|pause|stay|visit|deliver|reverse"


class CommandAgent:
    """Runs the steps with an ObjectSeekingAgent. `status` says what it is doing now; `done` when all steps are finished."""

    FOLLOW_M = 0.8

    def __init__(self, seeker, steps: list[Step], reach_m: float = 0.3):
        self.seeker, self.steps, self.reach_m = seeker, list(steps), reach_m
        self.i, self.t0, self.anchor = 0, None, None
        self.log: list[str] = []

    def __getattr__(self, name):
        return getattr(self.seeker, name)

    @property
    def done(self) -> bool:
        return self.i >= len(self.steps)

    @property
    def status(self) -> str:
        if self.done:
            return "done"
        s = self.steps[self.i]
        seen = self.seeker.object_xy is not None
        return {"find": f"{'driving to' if seen else 'looking for'} {s.what}", "follow": f"following {s.what}" if seen else
                f"looking for {s.what}", "return": "driving back to the start", "wait": f"waiting {s.amount:g} s",
                "forward": f"forward {s.amount:g} m", "back": f"back {s.amount:g} m"}[s.kind]

    def reset(self):
        self.seeker.reset()
        self.i, self.t0, self.anchor, self.log = 0, None, None, []

    def set_room(self, room):
        self.seeker.set_room(room)
        self.reset()

    def act(self, env, goal_ignored=None):
        a = self.seeker
        if not self.done:
            step = self.steps[self.i]
            if self.t0 is None:
                self._begin(step)
            if self._finished(step):
                self.log.append(f"{a.t:.1f} s: finished {step.kind} {step.what}".rstrip())
                self.i, self.t0 = self.i + 1, None
                if not self.done:
                    self._begin(self.steps[self.i])
        if self.done or self.steps[self.i].kind == "wait":
            a.hold = True
        return a.act(env)

    def _begin(self, step: Step):
        a = self.seeker
        self.t0, a.hold, a.fixed_goal, a.follow_m = a.t, False, None, None
        if a.inner._queue is not None:
            a.inner._queue = None
        if step.kind in ("find", "follow"):
            a.query, a.mode, a.object_xy, a.n_seen = step.what, "explore", None, 0
            a.follow_m = self.FOLLOW_M if step.kind == "follow" else None
        elif step.kind == "return":
            a.fixed_goal = np.zeros(2)  # the car's own odometry starts at (0, 0)
        elif step.kind in ("forward", "back"):
            s = a.odom.state().to_array()
            d = step.amount if step.kind == "forward" else -step.amount
            a.fixed_goal = s[:2] + d * np.array([np.cos(s[2]), np.sin(s[2])])

    def _finished(self, step: Step) -> bool:
        a = self.seeker
        if step.kind == "wait":
            return a.t - self.t0 >= step.amount
        if step.kind == "follow":
            return False  # until the next command
        target = a.fixed_goal
        if step.kind == "find":
            if a.object_xy is None:
                return False
            target = a.stop_point(a.odom.state().to_array()[:2])
        return float(np.linalg.norm(target - a.odom.state().to_array()[:2])) < self.reach_m


