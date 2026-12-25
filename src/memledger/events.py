"""Append-only event log with periodic checkpoints and exact replay.

The exact event-state tier makes non-commutative state queries verifiable: the
neural memory state is only a fast approximation, while the event log plus
deterministic replay is ground truth. The log is append-only and stores no KV
cache; a query replays from the nearest checkpoint.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from .data.generators.state_machine import Event, replay as replay_events


@dataclass(frozen=True)
class LoggedEvent:
    index: int
    payload: Any
    text: str = ""
    tokens: tuple[int, ...] = ()


class EventLog:
    """Append-only event store with exact checkpoint/replay.

    Args:
        initial_state: state before the first event.
        apply: ``apply(state, payload) -> new_state``. The returned state is
            treated as immutable from the log's point of view.
        checkpoint_every: store a deep copy every N events; 0 disables periodic
            checkpoints (only the initial state is kept).
        clone_state: optional copy function for snapshots; defaults to deepcopy.
    """

    def __init__(
        self,
        initial_state: Any,
        apply: Callable[[Any, Any], Any],
        *,
        checkpoint_every: int = 64,
        clone_state: Callable[[Any], Any] | None = None,
        tokenizer: Callable[[str], Sequence[int]] | None = None,
    ):
        if checkpoint_every < 0:
            raise ValueError("checkpoint_every must be non-negative")
        if not callable(apply):
            raise ValueError("apply must be callable")
        self._apply = apply
        self._clone = clone_state or copy.deepcopy
        self.checkpoint_every = int(checkpoint_every)
        self.tokenizer = tokenizer
        self._events: list[LoggedEvent] = []
        self._checkpoints: dict[int, Any] = {0: self._clone(initial_state)}
        self._current = self._clone(initial_state)

    def __len__(self) -> int:
        return len(self._events)

    @property
    def events(self) -> tuple[LoggedEvent, ...]:
        return tuple(self._events)

    @property
    def state(self) -> Any:
        """Current exact state (a copy; mutating it cannot corrupt the log)."""
        return self._clone(self._current)

    @property
    def n_tokens(self) -> int:
        return sum(len(event.tokens) for event in self._events)

    @property
    def nbytes(self) -> int:
        """Text/token/log storage estimate, not including checkpoints' KV."""
        text_bytes = sum(len(event.text.encode("utf-8")) for event in self._events)
        token_bytes = sum(len(event.tokens) * 4 for event in self._events)
        return text_bytes + token_bytes + 8 * len(self._events)

    def append(
        self,
        payload: Any,
        *,
        text: str = "",
        tokens: Sequence[int] | None = None,
    ) -> int:
        if tokens is None:
            if self.tokenizer is not None and text:
                tokens = self.tokenizer(text)
            else:
                tokens = ()
        token_tuple = tuple(int(t) for t in tokens)
        index = len(self._events)
        self._current = self._apply(self._current, payload)
        self._events.append(LoggedEvent(index, payload, text, token_tuple))
        position = index + 1
        if self.checkpoint_every and position % self.checkpoint_every == 0:
            self._checkpoints[position] = self._clone(self._current)
        return index

    def extend(self, items: Iterable[tuple[Any, str] | Any]) -> None:
        for item in items:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], str):
                payload, text = item
            else:
                payload, text = item, ""
            self.append(payload, text=text)

    def _nearest_checkpoint(self, upto: int) -> tuple[int, Any]:
        position = max((p for p in self._checkpoints if p <= upto), default=0)
        return position, self._clone(self._checkpoints[position])

    def state_at(self, upto: int | None = None) -> Any:
        """Recompute the exact state after the first ``upto`` events."""
        if upto is None:
            upto = len(self._events)
        if not 0 <= upto <= len(self._events):
            raise ValueError("upto must be in [0, len(events)]")
        if upto == len(self._events):
            return self.state
        position, state = self._nearest_checkpoint(upto)
        for event in self._events[position:upto]:
            state = self._apply(state, event.payload)
        return self._clone(state)

    def replay(self, upto: int | None = None) -> Any:
        """Alias for :meth:`state_at`."""
        return self.state_at(upto)

    @property
    def checkpoints(self) -> tuple[int, ...]:
        return tuple(sorted(self._checkpoints))

    @property
    def checkpoint_bytes(self) -> int:
        return len(self._checkpoints)

    @classmethod
    def from_register_machine(
        cls,
        sample,
        *,
        checkpoint_every: int = 64,
        tokenizer: Callable[[str], Sequence[int]] | None = None,
    ) -> "EventLog":
        """Wrap a :class:`StateSample` register-machine trace as an exact log."""
        initial = dict(sample.initial_state)
        modulus = sample.modulus

        def apply(state: dict[str, int], event: Event) -> dict[str, int]:
            return replay_events((event,), state, modulus)

        log = cls(
            initial,
            apply,
            checkpoint_every=checkpoint_every,
            tokenizer=tokenizer,
        )
        for event in sample.events:
            log.append(event, text=event.text)
        final = log.state
        expected = dict(sample.final_state)
        if final != expected:
            raise ValueError("replay does not match the sample's final state")
        return log

    def answer(self, target: str) -> int:
        state = self.state
        if not isinstance(state, dict) or target not in state:
            raise KeyError(target)
        return state[target]
