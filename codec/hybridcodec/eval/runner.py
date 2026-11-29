"""Shared plumbing for the per-metric scoring scripts.

score_wer.py, score_sim.py and score_utmos.py all walk the same
<n>_quantizer/ layout produced by infer_audios.py and all append to a CSV, so
that part lives here rather than three times over.
"""

import csv
import gc
import os


def quantizer_dirs(audio_dir):
    """The <n>_quantizer subdirectories of audio_dir, in numeric order."""
    if not os.path.isdir(audio_dir):
        raise SystemExit(f"not a directory: {audio_dir}")
    dirs = sorted(
        (d for d in os.listdir(audio_dir) if d.endswith("_quantizer")),
        key=lambda d: int(d.split("_")[0]),
    )
    if not dirs:
        raise SystemExit(f"no *_quantizer directories under {audio_dir}")
    return dirs


def n_quantizers(dirname):
    return int(dirname.split("_")[0])


def append_csv(path, header, rows):
    """Append rows, writing the header only when creating the file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)
    print(f"appended to {path}")


def print_table(title, columns, rows):
    """columns: list of (heading, width). rows: list of lists, pre-formatted."""
    width = sum(w for _, w in columns)
    print("\n" + "=" * width)
    print(title)
    print("=" * width)
    print("".join(f"{h:>{w}}" if i else f"{h:<{w}}"
                  for i, (h, w) in enumerate(columns)))
    print("-" * width)
    for r in rows:
        print("".join(f"{c:>{w}}" if i else f"{c:<{w}}"
                      for i, (c, (_, w)) in enumerate(zip(r, columns))))


def free_cuda():
    """Release a finished stage's GPU memory before the next one starts.

    Dropping the last Python reference is not enough: PyTorch's caching
    allocator holds freed blocks, so nvidia-smi keeps reporting them as used.
    Without this, running decode,wer,sim,utmos in one process pins the codec's
    ~32 GB through all three scoring stages, which on a shared card is how you
    OOM somebody else.
    """
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # torch absent or no CUDA -- nothing to release
        pass
