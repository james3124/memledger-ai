"""Register-machine events with exact, order-sensitive ground truth.

Events mutate named registers (set / add / multiply / xor / swap). The answer is
the final value of one register, computed by deterministic replay. Shuffling the
events changes the answer whenever the operations do not commute, which makes
this a cheap test for non-commutative state tracking.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

OPS = ("set", "add", "mul", "xor", "swap")


@dataclass(frozen=True)
class Event:
    op: str
    target: str
    other: str | None = None
    value: int | None = None
    text: str = ""


@dataclass(frozen=True)
class StateSample:
    events: tuple[Event, ...]
    registers: tuple[str, ...]
    initial_state: tuple[tuple[str, int], ...]
    final_state: tuple[tuple[str, int], ...]
    target: str
    question: str
    answer: int
    modulus: int

    def state_dict(self) -> dict[str, int]:
        return dict(self.final_state)

    def render(self) -> str:
        body = "\n".join(event.text for event in self.events)
        initial = ", ".join(f"{name}={value}" for name, value in self.initial_state)
        return f"Initial state: {initial}\n{body}\n\nQuestion: {self.question}\nAnswer:"


def replay(events: tuple[Event, ...], initial: dict[str, int], modulus: int) -> dict[str, int]:
    """Reference interpreter used by the generator and by the tests."""
    state = dict(initial)
    for event in events:
        if event.op == "set":
            state[event.target] = event.value
        elif event.op == "add":
            state[event.target] = (state[event.target] + event.value) % modulus
        elif event.op == "mul":
            state[event.target] = (state[event.target] * event.value) % modulus
        elif event.op == "xor":
            state[event.target] = (state[event.target] ^ event.value) % modulus
        elif event.op == "swap":
            other = event.other
            state[event.target], state[other] = state[other], state[event.target]
        else:  # pragma: no cover - guarded by the generator
            raise ValueError(f"unknown op {event.op}")
    return state


def generate_register_machine(
    seed: int = 0,
    n_events: int = 64,
    n_registers: int = 4,
    value_range: int = 64,
    modulus: int = 2**31,
    ask: str | None = None,
    shuffle_events: bool = False,
) -> StateSample:
    if n_events < 1:
        raise ValueError("n_events must be at least 1")
    if n_registers < 2:
        raise ValueError("n_registers must be at least 2")
    if value_range < 2:
        raise ValueError("value_range must be at least 2")

    rng = random.Random(seed)
    registers = tuple(f"r{i}" for i in range(n_registers))
    state = {name: rng.randrange(value_range) for name in registers}
    initial = dict(state)
    events: list[Event] = []

    for _ in range(n_events):
        op = rng.choice(OPS)
        if op == "swap":
            target, other = rng.sample(registers, 2)
            state[target], state[other] = state[other], state[target]
            events.append(Event(op, target, other=other, text=f"swap {target} {other}"))
        elif op == "set":
            target = rng.choice(registers)
            value = rng.randrange(value_range)
            state[target] = value
            events.append(Event(op, target, value=value, text=f"set {target} = {value}"))
        elif op == "add":
            target = rng.choice(registers)
            value = rng.randrange(1, value_range)
            state[target] = (state[target] + value) % modulus
            events.append(Event(op, target, value=value, text=f"add {value} to {target}"))
        elif op == "mul":
            target = rng.choice(registers)
            value = rng.randrange(2, 8)
            state[target] = (state[target] * value) % modulus
            events.append(Event(op, target, value=value, text=f"multiply {target} by {value}"))
        else:  # xor
            target = rng.choice(registers)
            value = rng.randrange(value_range)
            state[target] = (state[target] ^ value) % modulus
            events.append(Event(op, target, value=value, text=f"xor {target} with {value}"))

    if shuffle_events:
        rng.shuffle(events)

    final = replay(tuple(events), initial, modulus)
    target = ask if ask is not None else rng.choice(registers)
    if target not in registers:
        raise ValueError(f"unknown register {target}")

    return StateSample(
        events=tuple(events),
        registers=registers,
        initial_state=tuple(initial.items()),
        final_state=tuple(final.items()),
        target=target,
        question=f"What is the final value of {target}?",
        answer=final[target],
        modulus=modulus,
    )
