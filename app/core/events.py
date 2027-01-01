"""Minimal thread-safe pub-sub event bus for decoupled subsystem signaling."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

EventListener = Callable[[Any], None]


class EventBus:
    """Thread-safe publish/subscribe hub free of Qt dependencies.

    Subsystems publish named domain events (e.g., ``project.loaded``) while UI
    or worker layers subscribe without direct cross-layer imports.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[EventListener]] = defaultdict(list)

    def subscribe(self, event_name: str, listener: EventListener) -> None:
        """Register ``listener`` to be invoked whenever ``event_name`` is emitted."""
        with self._lock:
            listeners = self._subscribers[event_name]
            if listener not in listeners:
                listeners.append(listener)

    def unsubscribe(self, event_name: str, listener: EventListener) -> None:
        """Remove a previously registered ``listener`` for ``event_name``."""
        with self._lock:
            listeners = self._subscribers.get(event_name)
            if listeners and listener in listeners:
                listeners.remove(listener)

    def emit(self, event_name: str, payload: Any = None) -> None:
        """Deliver ``payload`` to a snapshot of current subscribers for ``event_name``."""
        # Copy listeners under the lock so handlers can safely subscribe/unsubscribe.
        with self._lock:
            active_listeners = list(self._subscribers.get(event_name, ()))

        for listener in active_listeners:
            try:
                listener(payload)
            except Exception:
                logger.exception(
                    "Unhandled error in listener for event '%s'", event_name
                )
