# vigra-py

Pure-Python reimplementation of the [VIGRA](https://github.com/ukoethe/vigra) computer vision library API, backed by NumPy, SciPy, and scikit-image.

## Install

```bash
pip install -e ".[dev]"
```

## Status

Core modules implemented in Python:

- `arraytypes` — tagged arrays and axis metadata
- `filters` — convolution, Gaussians, morphology, distance transforms, structure tensors
- `analysis` — labeling, watersheds, relabeling, superpixels
- `colors`, `geometry`, `impex`, `sampling`, `fourier`

Advanced C++-only areas are reimplemented in Python where practical (`graphs`, `learning`, `blockwise`, `histogram`, `noise`, `optimization`, `utilities`).

## Tests

```bash
pytest
```
