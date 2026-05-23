import numpy as np
import pytest
import vigra


def _impl_test_labelMultiArray(dtype):
    a = np.zeros((10, 10, 10, 10, 2), dtype=dtype)
    a[3:4, 5:8, 5:8, 5:8] = 100
    a[4:5, 8:10, 5:8, 5:8] = 100
    a[3:4, 1:4, 5:8, 5:8] = 200

    labeled = vigra.analysis.labelMultiArray(a)
    assert labeled.dtype == np.uint32
    assert labeled.max() == 4

    labeled = vigra.analysis.labelMultiArrayWithBackground(a)
    assert labeled.dtype == np.uint32
    assert labeled.max() == 3

    labeled = vigra.analysis.labelMultiArrayWithBackground(a, neighborhood="indirect")
    assert labeled.dtype == np.uint32
    assert labeled.max() == 2

    labeled = vigra.analysis.labelMultiArrayWithBackground(a, background_value=100)
    assert labeled.dtype == np.uint32
    assert labeled.max() == 2


def test_labelMultiArray():
    _impl_test_labelMultiArray(np.uint8)
    _impl_test_labelMultiArray(np.uint32)
    _impl_test_labelMultiArray(np.float32)


def _impl_test_applyMapping(dtype):
    original = np.arange(100, dtype=dtype).reshape(10, 10)
    mapping = dict(zip(original.flat[:], original.flat[:] + 100))

    remapped = vigra.analysis.applyMapping(original, mapping)
    assert remapped.dtype == original.dtype
    assert (remapped == original + 100).all()

    original_copy = original.copy()
    vigra.analysis.applyMapping(original_copy, mapping, out=original_copy)
    assert (original_copy == original + 100).all()

    mapping = dict(zip(original.flat[:], (original.flat[:] + 100).astype(np.uint64)))
    result = np.zeros_like(original, dtype=np.uint64)
    vigra.analysis.applyMapping(original, mapping, out=result)
    assert (result == original + 100).all()

    mapping = dict(zip(original.flat[:], (original.flat[:] + 100).astype(np.uint8)))
    result = np.zeros_like(original, dtype=np.uint8)
    vigra.analysis.applyMapping(original, mapping, out=result)
    assert (result == original + 100).all()

    for i in range(10):
        del mapping[i]

    remapped = vigra.analysis.applyMapping(original, mapping, allow_incomplete_mapping=True)
    assert (remapped[0] == original[0]).all()
    assert (remapped[1:] == original[1:] + 100).all()

    with pytest.raises(KeyError):
        vigra.analysis.applyMapping(original, mapping, allow_incomplete_mapping=False)


def test_applyMapping():
    _impl_test_applyMapping(np.uint8)
    _impl_test_applyMapping(np.uint32)
    _impl_test_applyMapping(np.uint64)


def _impl_test_unique(dtype):
    a = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29] + [2, 3, 5, 7, 11, 13, 17, 19, 23, 29], dtype=dtype)
    u = vigra.analysis.unique(a, sort=True)
    assert (u == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]).all()


def test_unique():
    _impl_test_unique(np.uint8)
    _impl_test_unique(np.uint32)
    _impl_test_unique(np.uint64)


def _impl_relabelConsecutive(dtype):
    start = 17
    a = np.random.randint(start, start + 100, size=(100, 100)).astype(dtype)
    a[-1] = np.arange(start, start + 100, dtype=dtype)

    a[:] *= 3
    consecutive, maxlabel, mapping = vigra.analysis.relabelConsecutive(a, start)

    assert consecutive.dtype == a.dtype
    assert maxlabel == consecutive.max()
    assert (vigra.analysis.applyMapping(a, mapping) == consecutive).all()
    assert (np.unique(consecutive) == np.arange(start, start + 100)).all()

    first_label_a = a[0, 0]
    first_label_c = consecutive[0, 0]
    assert ((a == first_label_a) == (consecutive == first_label_c)).all()

    orig = a.copy()
    consecutive, maxlabel, mapping = vigra.analysis.relabelConsecutive(a, start, out=a)
    assert consecutive is a
    assert maxlabel == consecutive.max()
    assert (vigra.analysis.applyMapping(orig, mapping) == consecutive).all()
    assert (np.unique(a) == np.arange(start, start + 100)).all()


def test_relabelConsecutive():
    _impl_relabelConsecutive(np.uint8)
    _impl_relabelConsecutive(np.uint32)
    _impl_relabelConsecutive(np.uint64)


def test_relabelConsecutive_keep_zeros():
    a = np.arange(1, 10, dtype=np.uint8)
    a[1::2] = 0

    consecutive, maxlabel, mapping = vigra.analysis.relabelConsecutive(a, start_label=100, keep_zeros=True)
    assert (consecutive[1::2] == 0).all()
    assert set(consecutive[0::2]) == set(range(100, 100 + len(consecutive[0::2])))
    assert maxlabel == consecutive.max()
    assert (vigra.analysis.applyMapping(a, mapping) == consecutive).all()

    consecutive, maxlabel, mapping = vigra.analysis.relabelConsecutive(a, start_label=100, keep_zeros=False)
    assert (np.unique(consecutive) == np.arange(100, 100 + 1 + len(a[::2]))).all()
    assert maxlabel == consecutive.max()
    assert (vigra.analysis.applyMapping(a, mapping) == consecutive).all()
