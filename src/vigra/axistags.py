"""Axis metadata types compatible with the VIGRA Python API."""

from __future__ import annotations

import copy
import json
from enum import IntFlag


class AxisType(IntFlag):
    Unknown = 0
    Space = 1
    Channels = 2
    Angle = 4
    Time = 8
    Frequency = 16
    Edge = 32
    List = 64
    NonChannel = Space | Angle | Time | Frequency | Edge | List


class AxisInfo:
    x = None
    y = None
    z = None
    c = None
    t = None

    def __init__(
        self,
        key: str = "?",
        typeFlags: AxisType = AxisType.Unknown,
        resolution: float = 0.0,
        description: str = "",
    ):
        self.key = key
        self.typeFlags = AxisType(typeFlags)
        self.resolution = resolution
        self.description = description

    def isSpatial(self) -> bool:
        return bool(self.typeFlags & AxisType.Space)

    def isChannel(self) -> bool:
        return bool(self.typeFlags & AxisType.Channels)

    def __repr__(self) -> str:
        return self.key

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "typeFlags": int(self.typeFlags),
            "resolution": self.resolution,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AxisInfo:
        return cls(
            key=data.get("key", "?"),
            typeFlags=AxisType(data.get("typeFlags", 0)),
            resolution=data.get("resolution", 0.0),
            description=data.get("description", ""),
        )


AxisInfo.x = AxisInfo("x", AxisType.Space)
AxisInfo.y = AxisInfo("y", AxisType.Space)
AxisInfo.z = AxisInfo("z", AxisType.Space)
AxisInfo.c = AxisInfo("c", AxisType.Channels)
AxisInfo.t = AxisInfo("t", AxisType.Time)


class AxisTags(list):
    def __init__(self, *tags: AxisInfo | str):
        if len(tags) == 1 and isinstance(tags[0], (list, tuple, AxisTags)):
            tags = tags[0]
        normalized: list[AxisInfo] = []
        for tag in tags:
            if isinstance(tag, str):
                normalized.append(getattr(AxisInfo, tag, AxisInfo(tag)))
            else:
                normalized.append(tag)
        super().__init__(normalized)

    def __str__(self) -> str:
        return " ".join(str(tag.key) for tag in self)

    def __repr__(self) -> str:
        return f"AxisTags({list(self)!r})"

    def copy(self) -> AxisTags:
        return AxisTags([copy.copy(tag) for tag in self])

    def index(self, key: str) -> int:
        for i, tag in enumerate(self):
            if tag.key == key:
                return i
        raise ValueError(f"Axis '{key}' not found")

    def channelIndex(self) -> int:
        return self.index("c")

    def hasChannelAxis(self) -> bool:
        return any(tag.isChannel() for tag in self)

    def dropChannelAxis(self) -> None:
        if self.hasChannelAxis():
            del self[self.channelIndex()]

    def permutationToOrder(self, order: str) -> list[int]:
        if order in ("C", "A"):
            return list(range(len(self)))
        if order == "F":
            return list(reversed(range(len(self))))
        if order == "V":
            perm = []
            for key in ("t", "z", "y", "x", "c"):
                try:
                    perm.append(self.index(key))
                except ValueError:
                    pass
            used = set(perm)
            perm.extend(i for i in range(len(self)) if i not in used)
            return perm
        raise ValueError(f"Unsupported order '{order}'")

    def transpose(self, permutation: list[int]) -> None:
        reordered = [self[i] for i in permutation]
        self.clear()
        self.extend(reordered)

    def toJSON(self) -> str:
        return json.dumps({"axes": [tag.to_dict() for tag in self]})

    @staticmethod
    def fromJSON(json_rep: str) -> AxisTags:
        payload = json.loads(json_rep)
        return AxisTags(AxisInfo.from_dict(item) for item in payload["axes"])
