# Localized Voltage Maps

Localized Voltage Maps (LVM) is the algorithm of the paper *Structure from Voltage* by Yoav Freund, Andreas Oslandsbotn,
Robi Bhattacharjee, Alexander Cloninger and Avighna Kukreja ([earlier version on arXiv](https://arxiv.org/abs/2203.00063)).
It makes maps of large datasets, and zooms into any region without starting over.

## Interactive demo

**[Try the demo in your browser](https://andreas.oslandsbotn.com/projects/embedding-zoom/)**

Draw a digit, and LVM and UMAP find its place among 50,000 others. Zoom in, and LVM opens a map of that region.

[![Animation: a 3 is drawn, and its place appears on the maps of LVM and UMAP. Then both maps zoom in. LVM opens a more detailed map of the region, and UMAP's map gets larger.](docs/pictures/demo.gif)](https://andreas.oslandsbotn.com/projects/embedding-zoom/)

The demo also compares the two in speed, memory and mistakes.

## The code

A Python proof of concept lives in `python/`; a C++ port is being built alongside it in `cpp/`.

## Layout

```
python/          the Python library: pyproject.toml, src/lvm/, tests/, examples/
cpp/             the C++ port
experiments/     experiments for the papers: common/ (shared tools), sfv/ (Structure from Voltage)
data/            downloaded datasets (not in git)
```

## System requirements

Python package requirements are tracked in `requirements.txt` /
`python/pyproject.toml` and installed normally via pip. The pieces below are
system-level (not pip-installable) and are only needed for specific parts
of the project:

- **`gfortran`** — needed to build LAPACK from source, which is a
  mandatory (non-optional) dependency of the `dlib` vcpkg port used by
  the `cpp/` build.
  ```
  sudo apt-get install -y gfortran
  ```

- **[vcpkg](https://github.com/microsoft/vcpkg)** (manifest mode) — manages
  the C++ dependencies (`eigen3`, `dlib`) declared in `cpp/vcpkg.json`.
  There's no apt package for it; it's bootstrapped from source:
  ```
  git clone https://github.com/microsoft/vcpkg.git ~/vcpkg
  ~/vcpkg/bootstrap-vcpkg.sh
  export VCPKG_ROOT="$HOME/vcpkg"   # add to ~/.bashrc to persist
  ```
  `cpp/CMakePresets.json` reads `VCPKG_ROOT` to locate vcpkg's toolchain
  file, so it must be set before running `cmake --preset default`.

## Python setup

One environment for the library, the GPU baselines, the benchmarks and the tests (Python 3.14, CUDA 13):

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e python/
git config core.hooksPath .githooks      # once per clone: refuses commits of large files
```

Add `python/[cholmod]` if you've installed `libsuitesparse-dev` and want the CHOLMOD backend.

## Reproducing the experiments

Datasets are never stored in git. MNIST is downloaded from OpenML on first use, cached in `data/` (ignored) and checked against fingerprints, so every reproduction uses exactly the same images; the other datasets are generated. To fetch them up front:

```
.venv/bin/python experiments/common/datasets.py --download
```

Embeddings (`*.npz`) are not in git either: the experiment scripts regenerate them. See `experiments/README.md` for the layout and the order to run things in.

## C++ setup

```
cd cpp
cmake --preset default
cmake --build build
```

## Licence

The code is under the [MIT licence](LICENSE), except `cuda-keyring_1.1-1_all.deb`, which is NVIDIA's.
