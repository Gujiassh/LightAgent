"""Cooperative cancellation primitives shared by runtime executions."""

from __future__ import annotations

import inspect
from threading import Event, Lock
from typing import Any, Callable
from uuid import uuid4
from weakref import WeakSet


class CancellationToken:
    """Thread-safe cooperative cancellation token with parent propagation."""

    def __init__(
            self,
            *,
            token_id: str | None = None,
            parent: "CancellationToken | None" = None,
            run_id: str | None = None,
    ):
        self.token_id = token_id or uuid4().hex
        self.parent = parent
        self.run_id = run_id
        self._event = Event()
        self._reason: str | None = None
        self._lock = Lock()
        self._wakeup = Event()
        self._children: WeakSet[CancellationToken] = WeakSet()
        if parent is not None:
            with parent._lock:
                parent._children.add(self)
            if parent.cancelled or parent._wakeup.is_set():
                self._wakeup.set()

    def _cancelled_token(self) -> CancellationToken | None:
        token = self
        while token is not None:
            if token._event.is_set():
                return token
            token = token.parent
        return None

    @property
    def cancelled(self) -> bool:
        return self._cancelled_token() is not None

    @property
    def reason(self) -> str | None:
        token = self._cancelled_token()
        return token._reason if token is not None else None

    def cancel(self, reason: str | None = None) -> bool:
        """Cancel once and return whether this call changed the token."""
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason or "cancelled"
            self._event.set()
        self._notify_waiters()
        return True

    def _notify_waiters(self) -> None:
        pending = [self]
        while pending:
            token = pending.pop()
            with token._lock:
                token._wakeup.set()
                pending.extend(token._children)

    def child(self, *, run_id: str | None = None) -> "CancellationToken":
        return CancellationToken(parent=self, run_id=run_id or self.run_id)

    def wait(self, timeout: float | None = None) -> bool:
        if self.cancelled:
            return True
        if self.parent is None:
            return self._event.wait(timeout)
        return self._wakeup.wait(timeout) or self.parent.cancelled


def accepts_keyword(function: Callable[..., Any], keyword: str) -> bool:
    """Return whether a callable explicitly or generically accepts a keyword."""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    parameter = parameters.get(keyword)
    return (parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )) or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


__all__ = ["CancellationToken", "accepts_keyword"]
