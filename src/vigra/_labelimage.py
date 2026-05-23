"""Connected-component labeling compatible with VIGRA labelImage."""

from __future__ import annotations

import numpy as np

_MAX_LABEL = 0x7FFFFFFF
_ANCHOR_BIT = 0x80000000
_DELETED_ANCHOR = 0xFFFFFFFF

_NEIGHBORS = ((0, -1), (-1, -1), (-1, 0), (-1, 1))  # left, topleft, top, topright
_LEFT, _TOP, _TOPRIGHT = 0, 2, 3


def _to_anchor(value: int) -> int:
    return value | _ANCHOR_BIT


def _from_anchor(value: int) -> int:
    return value & _MAX_LABEL


def _is_valid_anchor(value: int) -> bool:
    return (value & _ANCHOR_BIT) != 0 and value != _DELETED_ANCHOR


def _not_anchor(value: int) -> bool:
    return (value & _ANCHOR_BIT) == 0


class _UnionFindArray:
    def __init__(self, next_free_label: int = 1) -> None:
        self.labels = [_to_anchor(k) for k in range(next_free_label)]
        self.labels.append(_to_anchor(next_free_label))

    def find_index(self, index: int) -> int:
        root = index
        while _not_anchor(self.labels[root]):
            root = self.labels[root]
        while index != root:
            next_index = self.labels[index]
            self.labels[index] = root
            index = next_index
        return root

    def find_label(self, index: int) -> int:
        return _from_anchor(self.labels[self.find_index(index)])

    def make_union(self, left: int, right: int) -> int:
        i1 = self.find_index(left)
        i2 = self.find_index(right)
        if i1 == i2:
            return i1
        if i1 < i2:
            self.labels[i2] = i1
            return i1
        self.labels[i1] = i2
        return i2

    def make_new_index(self) -> int:
        index = _from_anchor(self.labels[-1])
        self.labels.append(_to_anchor(len(self.labels)))
        return index

    def make_contiguous(self) -> int:
        count = 0
        for i in range(len(self.labels) - 1):
            if _is_valid_anchor(self.labels[i]):
                self.labels[i] = _to_anchor(count)
                count += 1
            else:
                self.labels[i] = self.find_index(i)
        return count - 1


def _label_image_union_find(array: np.ndarray, neighborhood: int) -> np.ndarray:
    height, width = array.shape
    eight_neighbors = neighborhood == 8
    step = 1 if eight_neighbors else 2
    dest = np.zeros((height, width), dtype=np.int64)
    union_find = _UnionFindArray(1)

    for y in range(height):
        end_neighbor = _LEFT if y == 0 else (_TOPRIGHT if eight_neighbors else _TOP)
        for x in range(width):
            begin_neighbor = _TOP if x == 0 else _LEFT
            local_end = end_neighbor
            if x == width - 1 and local_end == _TOPRIGHT:
                local_end = _TOP

            neighbor_index = begin_neighbor
            while neighbor_index <= local_end:
                dy, dx = _NEIGHBORS[neighbor_index]
                ny, nx = y + dy, x + dx
                if array[ny, nx] == array[y, x]:
                    root = union_find.find_index(dest[ny, nx])
                    for merge_index in range(neighbor_index + 2, local_end + 1, step):
                        mdy, mdx = _NEIGHBORS[merge_index]
                        mny, mnx = y + mdy, x + mdx
                        if array[mny, mnx] == array[y, x]:
                            root = union_find.make_union(dest[mny, mnx], root)
                            break
                    dest[y, x] = root
                    break
                neighbor_index += step
            else:
                dest[y, x] = union_find.make_new_index()

    union_find.make_contiguous()
    for y in range(height):
        for x in range(width):
            dest[y, x] = union_find.find_label(dest[y, x])

    return dest.astype(np.uint32)


def _label_image_with_background(
    array: np.ndarray,
    neighborhood: int,
    background_value: int,
) -> np.ndarray:
    height, width = array.shape
    eight_neighbors = neighborhood == 8
    step = 1 if eight_neighbors else 2
    labels = np.full(height * width, -1, dtype=np.int64)

    for y in range(height):
        end_neighbor = _LEFT if y == 0 else (_TOPRIGHT if eight_neighbors else _TOP)
        for x in range(width):
            index = y * width + x
            if array[y, x] == background_value:
                labels[index] = -1
                continue

            begin_neighbor = _TOP if x == 0 else _LEFT
            local_end = end_neighbor
            if x == width - 1 and local_end == _TOPRIGHT:
                local_end = _TOP

            neighbor_index = begin_neighbor
            while neighbor_index <= local_end:
                dy, dx = _NEIGHBORS[neighbor_index]
                ny, nx = y + dy, x + dx
                if array[ny, nx] == array[y, x]:
                    root = labels[ny * width + nx]
                    for merge_index in range(neighbor_index + 2, local_end + 1, step):
                        mdy, mdx = _NEIGHBORS[merge_index]
                        mny, mnx = y + mdy, x + mdx
                        if array[mny, mnx] == array[y, x]:
                            other = labels[mny * width + mnx]
                            if root != other:
                                while root != labels[root]:
                                    root = labels[root]
                                while other != labels[other]:
                                    other = labels[other]
                                if other < root:
                                    labels[root] = other
                                    root = other
                                elif root < other:
                                    labels[other] = root
                            break
                    labels[index] = root
                    break
                neighbor_index += step
            else:
                labels[index] = index

    result = np.zeros((height, width), dtype=np.uint32)
    count = 0
    for y in range(height):
        for x in range(width):
            index = y * width + x
            if labels[index] == -1:
                continue
            if labels[index] == index:
                labels[index] = count
                count += 1
            else:
                labels[index] = labels[labels[index]]
            result[y, x] = labels[index] + 1

    return result


def label_image_union_find(array: np.ndarray, neighborhood: int = 4) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError("label_image_union_find(): input must be 2D")
    if neighborhood not in (4, 8):
        raise ValueError("labelImage(): neighborhood must be 4 or 8.")
    return _label_image_union_find(array, neighborhood)


def label_image_with_background(
    array: np.ndarray,
    neighborhood: int = 4,
    background_value: int = 0,
) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError("label_image_with_background(): input must be 2D")
    if neighborhood not in (4, 8):
        raise ValueError("labelImageWithBackground(): neighborhood must be 4 or 8.")
    return _label_image_with_background(array, neighborhood, background_value)
