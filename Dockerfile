# Multi-stage build for mace-cs (CPU only).
#
#   build    builds a wheel of the `models` and `dataset` packages
#   runtime  python:3.11-slim + CPU-only PyTorch + the wheel and its runtime dependencies
#   test     runtime + pytest + tblite, with tests/ copied in; runs the full suite
#
#   docker build --target runtime -t mace-cs:runtime .
#   docker build --target test    -t mace-cs:test .
#   docker run --rm mace-cs:test                 # runs pytest
#
# Pinned versions follow pyproject.toml and env/pip.lock.txt.

ARG PYTHON_VERSION=3.11
ARG TORCH_VERSION=2.15.0

# ---------------------------------------------------------------- build
FROM python:${PYTHON_VERSION}-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /src
RUN pip install --no-cache-dir build

# Only what the wheel needs: metadata plus the two packages.
COPY pyproject.toml README.md LICENSE ./
COPY models/ models/
COPY dataset/ dataset/
RUN python -m build --wheel --outdir /wheels

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime
ARG TORCH_VERSION

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 1. CPU-only PyTorch first: the largest layer and the one that changes least, so it is
#    cached across code changes. Installing it before the wheel stops pip from pulling the
#    CUDA build from PyPI (`torch==2.15.0` in pyproject is satisfied by 2.15.0+cpu).
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" \
        --index-url https://download.pytorch.org/whl/cpu

# 2. The project wheel and its remaining runtime dependencies (mace-torch, e3nn, ase, rdkit, ...).
COPY --from=build /wheels/ /tmp/wheels/
RUN pip install --no-cache-dir /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels

RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /home/app
CMD ["python", "-c", "import models, dataset, mace, torch; print('mace-cs OK, torch', torch.__version__)"]

# ---------------------------------------------------------------- test
FROM runtime AS test
USER root
# tblite (GFN2-xTB) is needed only by the data-pipeline tests; manylinux wheels exist for cp311.
RUN pip install --no-cache-dir pytest "tblite==0.8.0"
USER app
WORKDIR /home/app/mace-cs
# Tests import the installed wheel; no source tree is copied, so they test what ships.
COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app tests/ tests/
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
