"""Priority queue utilities."""

from __future__ import annotations

import heapq

import numpy as np


class ChangeablePriorityQueueFloat32Min:
    """Min-priority queue with decrease-key and delete support."""

    def __init__(self, capacity: int):
        self._capacity = int(capacity)
        self._priorities = np.full(self._capacity, np.inf, dtype=np.float32)
        self._heap: list[tuple[float, int]] = []
        self._active = np.zeros(self._capacity, dtype=bool)
        self._size = 0

    def _cleanup(self) -> None:
        while self._heap:
            priority, index = self._heap[0]
            if self._active[index] and self._priorities[index] == priority:
                break
            heapq.heappop(self._heap)

    def push(self, index: int, priority: float | np.ndarray | None = None) -> None:
        if isinstance(index, np.ndarray):
            priorities = np.asarray(priority, dtype=np.float32)
            for item, value in zip(index.ravel(), priorities.ravel()):
                self.push(int(item), float(value))
            return
        index = int(index)
        if index < 0 or index >= self._capacity:
            raise IndexError("index out of range")
        value = np.float32(priority)
        if not self._active[index]:
            self._size += 1
        self._active[index] = True
        self._priorities[index] = value
        heapq.heappush(self._heap, (float(value), index))

    def pop(self) -> int:
        self._cleanup()
        if not self._heap:
            raise IndexError("pop from empty priority queue")
        _, index = heapq.heappop(self._heap)
        self._active[index] = False
        self._size -= 1
        return index

    def top(self) -> int:
        self._cleanup()
        if not self._heap:
            raise IndexError("top from empty priority queue")
        return self._heap[0][1]

    def topPriority(self) -> float:
        self._cleanup()
        if not self._heap:
            raise IndexError("topPriority from empty priority queue")
        return float(self._heap[0][0])

    def deleteItem(self, index: int) -> None:
        index = int(index)
        if index < 0 or index >= self._capacity:
            raise IndexError("index out of range")
        if self._active[index]:
            self._active[index] = False
            self._priorities[index] = np.inf
            self._size -= 1

    def contains(self, index: int) -> bool:
        index = int(index)
        return 0 <= index < self._capacity and bool(self._active[index])

    def empty(self) -> bool:
        self._cleanup()
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __empty__(self) -> bool:
        return self.empty()
