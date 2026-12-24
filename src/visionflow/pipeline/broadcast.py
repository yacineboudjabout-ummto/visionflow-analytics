"""Bridges worker threads to asyncio subscribers, dropping stale messages for slow ones."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Generic, TypeVar

T = TypeVar("T")


class Subscription(Generic[T]):
    """A one-slot mailbox. A new message overwrites an unread one, so a reader never falls behind."""

    def __init__(self) -> None:
        self._item: T | None = None
        self._ready = asyncio.Event()
        self.dropped = 0

    def offer(self, item: T) -> None:
        if self._item is not None:
            self.dropped += 1
        self._item = item
        self._ready.set()

    async def get(self) -> T:
        await self._ready.wait()
        item, self._item = self._item, None
        self._ready.clear()
        assert item is not None
        return item


class Broadcaster(Generic[T]):
    """``publish`` may be called from any thread. Everything else runs on the event loop."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[Subscription[T]] = set()
        self._pending: T | None = None
        self._scheduled = False
        self._lock = threading.Lock()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def publish(self, item: T) -> None:
        loop = self._loop
        if loop is None or not self._subscribers:
            return
        with self._lock:
            self._pending = item
            if self._scheduled:  # the loop has not picked up the previous one yet: replace it
                return
            self._scheduled = True
        try:
            loop.call_soon_threadsafe(self._deliver)
        except RuntimeError:  # the loop closed during shutdown
            self._loop = None

    def _deliver(self) -> None:
        with self._lock:
            item, self._pending, self._scheduled = self._pending, None, False
        if item is not None:
            for subscriber in self._subscribers:
                subscriber.offer(item)

    @contextmanager
    def subscribe(self) -> Iterator[Subscription[T]]:
        subscription: Subscription[T] = Subscription()
        self._subscribers.add(subscription)
        try:
            yield subscription
        finally:
            self._subscribers.discard(subscription)
