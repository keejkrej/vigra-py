import numpy as np
import pytest
import vigra


def assert_raises(error, func, *args, **kwargs):
    with pytest.raises(error):
        func(*args, **kwargs)


def checkAboutSame(i1, i2):
    assert i1.shape == i2.shape
    difference = np.sum(np.abs(i1 - i2)) / float(np.size(i1))
    assert difference < 5


def checkEqual(i1, i2):
    assert i1.shape == i2.shape
    assert (i1 == i2).all()


def test_convexHull():
    points = np.array([[0, 0], [2, 0], [2, 1], [0, 1], [1, 0.5]], dtype=np.float32)
    res = np.array([[0, 0], [0, 1], [2, 1], [2, 0], [0, 0]], dtype=np.float32)
    res = vigra.taggedView(res)
    hull = vigra.geometry.convexHull(points)
    checkAboutSame(hull, res)
    hull = vigra.geometry.convexHull(vigra.taggedView(points))
    checkAboutSame(res, hull)
    assert_raises(ValueError, vigra.geometry.convexHull, points.transpose())
    assert_raises(ValueError, vigra.geometry.convexHull, points.astype(np.uint8))
    assert_raises(ValueError, vigra.geometry.convexHull, 0, "a")


def test_convolveOneDimension():
    im = np.array(
        [[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]],
        dtype=np.float64,
    )
    imc = np.array(
        [[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 0, 0, 0, 0]],
        dtype=np.float64,
    )
    k = vigra.filters.explictKernel(-1, 1, np.array([1, 2, 3], dtype=np.float64))
    res = vigra.filters.convolveOneDimension(im, 0, k)
    checkAboutSame(res, imc)
    assert_raises(ValueError, vigra.filters.convolveOneDimension, im)
    assert_raises(ValueError, vigra.filters.convolveOneDimension, im, 0)
    assert_raises(ValueError, vigra.filters.convolveOneDimension, im.astype(np.uint8), 0, k)
    assert_raises(ValueError, vigra.filters.convolveOneDimension, [0, 1], 0, k)


def test_convolve():
    im = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    imc0 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 2, 3, 0],
            [0, 4, 5, 6, 0],
            [0, 7, 8, 9, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    k = vigra.filters.Kernel2D()
    k.initExplicitly(
        (-1, -1),
        (1, 1),
        np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64),
    )
    res = vigra.filters.convolve(im, k)
    checkAboutSame(res, imc0)
    assert_raises(ValueError, vigra.filters.convolve, im)
    assert_raises(ValueError, vigra.filters.convolve, im.astype(np.uint8), k)
    assert_raises(ValueError, vigra.filters.convolve, [0, 1], k)

    imc1 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 2, 3, 0],
            [0, 2, 4, 6, 0],
            [0, 3, 6, 9, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    k = vigra.filters.Kernel1D()
    k.initExplicitly(-1, 1, np.array([1, 2, 3], dtype=np.float64))
    res = vigra.filters.convolve(im, k)
    checkAboutSame(res, imc1)

    imc2 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0.5, 1, 2, 0],
            [0, 1, 2, 4, 0],
            [0, 1.5, 3, 6, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    k0 = vigra.filters.explictKernel(-1, 1, np.array([1, 2, 3], dtype=np.float64))
    k1 = vigra.filters.explictKernel(-1, 1, np.array([0.5, 1, 2], dtype=np.float64))
    res = vigra.filters.convolve(im, (k0, k1))
    checkAboutSame(res, imc2)


def test_gaussianSmoothing():
    im = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float64)
    imc = np.array(
        [
            [0.04532707, 0.16757448, 0.04532707],
            [0.16757448, 0.61952398, 0.16757448],
            [0.04532707, 0.16757448, 0.04532707],
        ]
    )
    res = vigra.filters.gaussianSmoothing(im, 0.5)
    checkAboutSame(res, imc)
    assert_raises(ValueError, vigra.filters.gaussianSmoothing, im)
    assert_raises(ValueError, vigra.filters.gaussianSmoothing, im.astype(np.int8), 0.5)


def test_laplacianOfGaussian():
    im = np.zeros((6, 5), dtype=np.float64)
    im[2, 2] = 1
    imc = np.array(
        [
            [0.07002893, 0.08373281, 0.08667994, 0.08373281, 0.07002893],
            [0.08373281, 0.0174964, -0.08323153, 0.0174964, 0.08373281],
            [0.08646211, -0.0837286, -0.31618431, -0.0837286, 0.08646211],
            [0.07846283, 0.00859282, -0.09564048, 0.00859282, 0.07846283],
            [0.0352323, 0.04236348, 0.04414477, 0.04236348, 0.0352323],
            [0.01053995, 0.01780715, 0.0248179, 0.01780715, 0.01053995],
        ]
    )
    res = vigra.filters.laplacianOfGaussian(im)
    checkAboutSame(res, imc)
    assert_raises(ValueError, vigra.filters.laplacianOfGaussian, im.astype(np.uint8))


def test_gaussianDivergence():
    im = np.zeros((5, 5, 2), dtype=np.float64)
    im[2, 2] = [0, 1]
    imc = np.array(
        [
            [0.0, 2.47013247e-02, 5.96311195e-19, -2.47013247e-02, 0.0],
            [0.0, 5.63656325e-02, 1.35525272e-18, -5.63656325e-02, 0.0],
            [0.0, 9.12597369e-02, 2.16840434e-18, -9.12597369e-02, 0.0],
            [0.0, 5.63656325e-02, 1.35525272e-18, -5.63656325e-02, 0.0],
            [0.0, 2.47013247e-02, 5.96311195e-19, -2.47013247e-02, 0.0],
        ]
    )
    res = vigra.filters.gaussianDivergence(im)
    checkAboutSame(res, imc)
    assert_raises(ValueError, vigra.filters.gaussianDivergence, np.zeros((5, 6, 3), dtype=np.float64))
    assert_raises(ValueError, vigra.filters.gaussianDivergence, np.zeros((10, 11, 12, 2), dtype=np.float64))


def test_multiBinaryErosionDilation():
    im = np.array(
        [[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]],
        dtype=np.uint8,
    )
    imc = np.array(
        [[0, 1, 1, 0, 0], [1, 1, 1, 1, 0], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]],
        dtype=np.uint8,
    )
    imc2 = np.array(
        [[1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]],
        dtype=np.uint8,
    )
    res = vigra.filters.multiBinaryErosion(imc, 1)
    checkEqual(res, im)
    assert_raises(ValueError, vigra.filters.multiBinaryErosion, imc)
    assert_raises(ValueError, vigra.filters.multiBinaryErosion, imc.astype(np.float64))
    res = vigra.filters.multiBinaryDilation(im, 1)
    checkEqual(res, imc)
    assert_raises(ValueError, vigra.filters.multiBinaryDilation, im)
    assert_raises(ValueError, vigra.filters.multiBinaryDilation, im.astype(np.float64))

    res = vigra.filters.multiBinaryOpening(im, 1)
    checkEqual(res, np.zeros((4, 5), dtype=np.uint8))
    res = vigra.filters.multiBinaryOpening(imc, 1)
    checkEqual(res, imc)
    assert_raises(ValueError, vigra.filters.multiBinaryOpening, im)
    assert_raises(ValueError, vigra.filters.multiBinaryOpening, im.astype(np.float64))
    res = vigra.filters.multiBinaryClosing(im, 1)
    checkEqual(res, im)
    res = vigra.filters.multiBinaryClosing(imc, 1)
    checkEqual(res, imc2)
    assert_raises(ValueError, vigra.filters.multiBinaryClosing, im)
    assert_raises(ValueError, vigra.filters.multiBinaryClosing, im.astype(np.float64))


def test_multiGrayscaleErosionDilation():
    im = np.array(
        [[0, 0, 0, 0, 0], [0, 128, 100, 0, 0], [0, 0, 128, 0, 0], [0, 0, 0, 0, 0]],
        dtype=np.uint8,
    )
    imc0 = np.array(
        [[0, 0, 0, 0, 0], [0, 81, 81, 0, 0], [0, 0, 81, 0, 0], [0, 0, 0, 0, 0]],
        dtype=np.uint8,
    )
    imc1 = np.array(
        [[56, 92, 64, 28, 0], [92, 128, 100, 64, 0], [56, 92, 128, 92, 0], [0, 56, 92, 56, 0]],
        dtype=np.uint8,
    )
    imc2 = np.array(
        [[0, 47, 19, 0, 0], [47, 128, 100, 19, 0], [0, 47, 128, 47, 0], [0, 0, 47, 0, 0]],
        dtype=np.uint8,
    )
    res = vigra.filters.multiGrayscaleErosion(im, 9)
    checkEqual(res, imc0)
    assert_raises(ValueError, vigra.filters.multiGrayscaleErosion, im)
    assert_raises(ValueError, vigra.filters.multiGrayscaleErosion, im.astype(np.int16), 9)
    res = vigra.filters.multiGrayscaleDilation(im, 6)
    checkEqual(res, imc1)
    assert_raises(ValueError, vigra.filters.multiGrayscaleDilation, im)
    assert_raises(ValueError, vigra.filters.multiGrayscaleDilation, im.astype(np.int16), 6)

    res = vigra.filters.multiGrayscaleOpening(im, 9)
    checkEqual(res, imc0)
    assert_raises(ValueError, vigra.filters.multiGrayscaleOpening, im)
    assert_raises(ValueError, vigra.filters.multiGrayscaleOpening, im.astype(np.int16), 9)
    res = vigra.filters.multiGrayscaleClosing(im, 9)
    checkEqual(res, imc2)
    assert_raises(ValueError, vigra.filters.multiGrayscaleClosing, im)
    assert_raises(ValueError, vigra.filters.multiGrayscaleClosing, im.astype(np.int16), 9)


def test_distanceTransform():
    im = np.array(
        [[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]],
        dtype=np.uint32,
    )
    s2 = 1.41421354
    s5 = 2.23606801
    imd = np.array(
        [
            [s2, 1, 1, s2, s5],
            [1, 0, 0, 1, 2],
            [s2, 1, 0, 1, 2],
            [s5, s2, 1, s2, s5],
        ],
        dtype=np.float32,
    )
    res = vigra.filters.distanceTransform(im)
    checkAboutSame(res, imd)
    assert_raises(ValueError, vigra.filters.distanceTransform, np.zeros((5, 6, 7, 8), dtype=np.float32))

    im = im.astype(np.float32)
    imd = np.array(
        [
            [[1, 1], [1, 0], [1, 0], [1, -1], [1, -2]],
            [[0, 1], [0, 0], [0, 0], [0, -1], [0, -2]],
            [[-1, 1], [0, 1], [0, 0], [0, -1], [0, -2]],
            [[-1, 2], [-1, 1], [-1, 0], [-1, -1], [-1, -2]],
        ],
        dtype=np.float32,
    )
    res = vigra.filters.vectorDistanceTransform(im)
    checkAboutSame(res, imd)
    assert_raises(
        ValueError,
        vigra.filters.vectorDistanceTransform,
        np.zeros((5, 6, 7, 8), dtype=np.float32),
    )


def test_labelImage():
    im = np.array([[1, 1, 2, 2], [1, 0, 2, 2], [0, 0, 1, 1]], dtype=np.uint8)
    imd0 = np.array([[1, 1, 2, 2], [1, 3, 2, 2], [3, 3, 4, 4]], dtype=np.uint8)
    imd1 = np.array([[1, 1, 2, 2], [1, 0, 2, 2], [0, 0, 3, 3]], dtype=np.uint8)
    res = vigra.analysis.labelImage(im)
    checkEqual(res, imd0)
    vigra.analysis.labelImage(im, "direct")
    assert_raises(ValueError, vigra.analysis.labelImage, im.astype(np.float64))
    assert_raises(ValueError, vigra.analysis.labelImage, np.zeros((3, 4, 5), dtype=np.uint8))
    res = vigra.analysis.labelImageWithBackground(im)
    checkEqual(res, imd1)
    vigra.analysis.labelImageWithBackground(im, "direct")
    assert_raises(ValueError, vigra.analysis.labelImageWithBackground, im.astype(np.float64))
    assert_raises(
        ValueError,
        vigra.analysis.labelImageWithBackground,
        np.zeros((3, 4, 5), dtype=np.uint8),
    )


def test_applyColortable():
    vigra.colors.applyColortable(
        np.zeros((10, 11), dtype=np.uint8), np.zeros((10, 4), dtype=np.uint8)
    )
    assert_raises(ValueError, vigra.colors.applyColortable, np.zeros((10, 11), dtype=np.uint8))
    assert_raises(
        ValueError,
        vigra.colors.applyColortable,
        np.zeros((10, 11), dtype=np.uint8),
        np.zeros((10, 4), dtype=np.uint32),
    )
    assert_raises(
        ValueError,
        vigra.colors.applyColortable,
        np.zeros((10, 11, 12), dtype=np.uint8),
        np.zeros((10, 4), dtype=np.uint8),
    )


def test_linearRangeMapping():
    im = np.zeros((10, 11), dtype=np.uint8)
    im[5, 5] = 128
    vigra.colors.linearRangeMapping(im)
    im = np.zeros((10, 11, 12, 13), dtype=np.uint8)
    im[5, 5, 5, 6] = 128
    assert_raises(ValueError, vigra.colors.linearRangeMapping, im)
