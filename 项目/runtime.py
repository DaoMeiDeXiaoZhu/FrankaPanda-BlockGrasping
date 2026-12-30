"""Configure an offscreen renderer before importing MuJoCo."""
import argparse
import os
import sys


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def configure(device):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Install PyTorch with CUDA support or select --device cpu.")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl" if device == "cuda" else "osmesa")
    return device
