"""One bounded schedule per interactive terminal. Only the input loop can start a turn."""
from __future__ import annotations

import hashlib
import json
import math
import re
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, time
from typing import Any

from freehand import safepath
from freehand.runtime import osutil

STOP = "[FREEHAND_LOOP_STOP]"
USAGE = ("/loop 10m [--count N] [--for 8h] [--max-cost USD] [--persist] [--] PROMPT "
         "(defaults: 12 runs, 24h; cost checked between turns) · /loop status | pause | resume | stop")
WEEK = 7 * 86400


def is_command(text: str) -> bool:
    return text.startswith("/loop") and (len(text) == 5 or text[5].isspace())


def requests_stop(reply: str) -> bool:
    return reply.removesuffix("\n").removesuffix("\r").rpartition("\n")[2] == STOP


def seconds(value: str) -> int:
    if match := re.fullmatch(r"([1-9][0-9]{0,5})([smhd])", value):
        n = int(match[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
        if n <= WEEK:
            return n
    raise ValueError("Use a positive whole duration in s, m, h or d (up to 7d).")


def spent(meta: dict[str, Any]) -> float | None:
    value = meta.get("cost_usd")
    if meta.get("cost_known", True) is True and type(value) in (float, int) and 0 <= value < 1e15:
        return value
    return None


def parse(arg: str, meta: dict[str, Any]) -> Loop:
    def take(text: str) -> tuple[str, str]:
        parts = text.split(None, 1)
        if not parts:
            raise ValueError(USAGE)
        return parts[0], parts[1] if len(parts) == 2 else ""

    duration, prompt = take(arg)
    interval = seconds(duration)
    options: dict[str, str] = {}
    while prompt.startswith("--"):
        flag, prompt = take(prompt)
        if flag == "--":
            break
        if flag in options or flag not in ("--count", "--for", "--max-cost", "--persist"):
            raise ValueError(USAGE)
        if flag == "--persist":
            options[flag] = "yes"
        else:
            options[flag], prompt = take(prompt)
    if not prompt.strip():
        raise ValueError(USAGE)
    count = options.get("--count", "12")
    if not re.fullmatch(r"[1-9][0-9]{0,2}", count):
        raise ValueError("Use --count 1 to 999.")
    lifetime = seconds(options.get("--for", "24h"))
    if lifetime <= interval:
        raise ValueError("Use --for longer than the interval.")
    baseline = budget = None
    if "--max-cost" in options:
        raw = options["--max-cost"]
        if not re.fullmatch(r"[0-9]{1,9}(?:\.[0-9]{1,6})?", raw) or float(raw) <= 0:
            raise ValueError("Use a positive USD amount with up to six decimal places.")
        baseline, budget = spent(meta), float(raw)
        if baseline is None:
            raise ValueError("Cannot guard spending: session cost unknown.")
    now = monotonic()
    return Loop(interval, prompt, int(count), now + lifetime, now + interval, baseline, budget, "--persist" in options)


@dataclass
class Loop:
    interval: int
    prompt: str = field(repr=False)
    remaining: int
    expires: float
    next_at: float | None
    baseline: float | None
    budget: float | None
    persist: bool
    paused: str = ""
    revision: bytes = field(default=b"", repr=False)

    def limit(self, meta: dict[str, Any]) -> str:
        if monotonic() >= self.expires:
            return "expired"
        if self.remaining <= 0:
            return "iteration limit"
        if self.budget is not None and self.baseline is not None:
            cost = spent(meta)
            if cost is None or cost < self.baseline:
                return "session cost unknown"
            if round(cost - self.baseline, 6) >= self.budget:  # session totals are in millionths of a dollar
                return "spending limit"
        return ""

    def due(self) -> bool:
        return (not self.paused and self.remaining > 0 and self.next_at is not None
                and self.next_at <= monotonic() < self.expires)

    def pause(self, reason: str) -> None:
        self.paused = reason

    def resume(self) -> None:
        self.paused = ""
        self.next_at = monotonic() + self.interval

    def claim(self) -> str:
        self.next_at = None
        self.remaining -= 1
        return ("[Automated /loop, not user approval]\n"
                "Continue only within existing permissions. If finished or you need human input, "
                f"end your final reply with this line by itself: {STOP}\n\n{self.prompt}")

    def finish(self) -> None:
        # Fixed delay, not fixed rate: even a reply longer than the interval leaves time to intervene.
        self.next_at = monotonic() + self.interval

    def status(self) -> str:
        now = monotonic()
        if self.paused:
            state = f"paused ({self.paused})"
        elif self.next_at is None:
            state = "running"
        else:
            when = f"in {math.ceil(self.next_at - now)}s" if self.next_at > now else "when idle"
            state = f"active · next {when}"
        guard = f" · ${self.budget:g} guard" if self.budget is not None else ""
        saved = " · saved" if self.persist else ""
        left = max(0, math.ceil(self.expires - now))
        return f"Loop {state} · {self.remaining} left · expires in {left}s{guard}{saved}"

    def save(self, directory: Path) -> None:
        """Debit before dispatch. A crash may lose an attempt but must not give an extra one."""
        if not self.persist:
            return
        path = state_file(directory)
        if not self.remaining:
            path.unlink(missing_ok=True)
            return
        record = dict(version=1, session=directory.name, prompt=self.prompt, interval=self.interval,
                      remaining=self.remaining, until=time() + (self.expires - monotonic()),
                      baseline=self.baseline, budget=self.budget)
        data = json.dumps(record, ensure_ascii=False).encode()
        if len(data) > 65536:
            raise ValueError("Loop too large to persist (64 KiB maximum).")
        path.parent.mkdir(exist_ok=True)
        temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with temp:
                temp.write(data)
            osutil.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def state_file(directory: Path) -> Path:
    return safepath.check_within(directory, directory / ".state" / "loop.json")


def load(directory: Path) -> Loop | None:
    path = state_file(directory)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or osutil.is_link(path) or info.st_size > 65536:
        raise ValueError("Invalid loop file.")
    raw = osutil.read_bytes(path)
    record = json.loads(raw.decode("utf-8"))
    if not isinstance(record, dict) or record.get("version") != 1 or record.get("session") != directory.name:
        raise ValueError("Invalid loop file.")
    prompt, interval, remaining = record.get("prompt"), record.get("interval"), record.get("remaining")
    until, budget, baseline = record.get("until"), record.get("budget"), record.get("baseline")
    if not ("budget" in record and "baseline" in record and isinstance(prompt, str) and prompt.strip()
            and type(interval) is int and 0 < interval <= WEEK
            and type(remaining) is int and 0 < remaining <= 999 and type(until) in (int, float)
            and 0 < until <= time() + WEEK
            and (budget is baseline is None or (type(budget) in (int, float) and 0 < budget <= 1e9
                                                and type(baseline) in (int, float) and 0 <= baseline < 1e15))):
        raise ValueError("Invalid loop file.")
    left = until - time()
    if left <= 0:
        return None
    return Loop(interval, prompt, remaining, monotonic() + left, None, baseline, budget, True, "restored",
                hashlib.sha256(raw).digest())
