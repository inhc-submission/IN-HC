"""Segment-level training data for Kaldi data dirs.

Works for dirs where every file is one utterance (`utt2dur`) and for dirs of
long recordings that hold many utterances (`segments`). Items are indexed by
*segment*, only the crop is read from disk, and segments are sampled in
proportion to their duration:

  SegmentIndex    compact, mmap-able arrays built once from `segments` + `wav.scp`
                  (or from `utt2dur` for dirs without `segments`), cached on disk.
  SegmentDataset  seeks and reads only the crop (plus a little filter context)
                  with soundfile, resamples just that, returns owned tensors.
  SegmentSampler  rank-aware, duration-weighted (or uniform) sampling.
  build_dataloader  wires the three together for hydra.

"""

import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from array import array

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

INDEX_VERSION = 1
# SEGMENT_DATASET_STATS=<N>: every N items, each loader worker prints its own
# throughput and where the time went. Off by default.
STATS_EVERY = int(os.environ.get("SEGMENT_DATASET_STATS", "0") or 0)
# SEGMENT_DATASET_SLOW_STEP_MS=<ms>: with STATS_EVERY set, also print every training step
# at least this long, with its wall-clock start/end, to line up with node monitoring.
SLOW_STEP_MS = float(os.environ.get("SEGMENT_DATASET_SLOW_STEP_MS", "0") or 0)
# a segment this close under min_duration is kept: `end - start` in float
# arithmetic lands a hair below the nominal value for many exact-3.2 s segments
DURATION_EPS = 1e-6


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def dist_info():
    """(rank, world_size) -- from torch.distributed if it is up, else the env
    vars accelerate/torchrun set, else a single process."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


def collate_fn(samples):
    """Items -> the batch dict the trainer reads."""
    return {
        "input_features": pad_sequence([s["speech_feat"] for s in samples],
                                       batch_first=True, padding_value=0),
        "attention_mask": pad_sequence([s["speech_feat_mask"].float() for s in samples],
                                       batch_first=True, padding_value=0),
        "speech_token_len": torch.tensor([len(s["speech_feat_mask"]) for s in samples]),
        "speech": pad_sequence([s["speech"].squeeze(0) for s in samples],
                               batch_first=True, padding_value=0),
        "speech_lens": torch.tensor([s["speech"].shape[-1] for s in samples]),
        "uttid": [s["uttid"] for s in samples],
        "text": [s["text"] for s in samples],
        "speaker": [s["speaker"] for s in samples],
        "duration": sum(s["duration"] for s in samples if s["duration"] is not None),
        "load_audio_time": max(s["load_audio_time"] for s in samples),
    }


def mirror_path(mirror, path):
    """Where `path` lives inside a local mirror: the mirror root plus the full source path."""
    return mirror.rstrip("/") + "/" + path.lstrip("/")


# --------------------------------------------------------------------------- #
# index
# --------------------------------------------------------------------------- #
def default_min_duration(segment_length, codec_sample_rate):
    return segment_length / codec_sample_rate


def _index_signature(data_dir, min_duration, max_duration):
    data_dir = os.path.realpath(data_dir)
    files = []
    for name in ("wav.scp", "segments", "utt2dur"):
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            st = os.stat(p)
            files.append([name, st.st_size, int(st.st_mtime)])
    sig = {
        "version": INDEX_VERSION,
        "data_dir": data_dir,
        "files": files,
        # float(): a config's `0` and a CLI's `0.0` must name the same index
        "min_duration": float(min_duration),
        "max_duration": None if max_duration is None else float(max_duration),
    }
    key = hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]
    return key, sig


def build_index(data_dir, out_dir, min_duration, max_duration=None, log=print):
    """Parse the Kaldi files and write the index to `out_dir` atomically.

    Ids are handled as raw bytes throughout -- never parsed as numbers, so ids
    such as `1e19424957` cannot be mangled.
    """
    t0 = time.time()
    wavscp = os.path.join(data_dir, "wav.scp")
    segfile = os.path.join(data_dir, "segments")
    durfile = os.path.join(data_dir, "utt2dur")

    # ---- recordings ----
    reco_idx = {}
    dir_idx = {}
    reco_dir = array("i")
    names = bytearray()
    name_off = array("q", [0])
    with open(wavscp, "rb") as f:
        for ln, line in enumerate(f, 1):
            parts = line.split(None, 1)
            if not parts:
                continue
            if len(parts) != 2:
                raise ValueError(f"{wavscp}:{ln}: expected '<recording-id> <path>'")
            rid, path = parts[0], parts[1].strip()
            if path.endswith(b"|"):
                raise ValueError(f"{wavscp}:{ln}: piped wav.scp entries are not supported")
            if rid in reco_idx:
                raise ValueError(f"{wavscp}:{ln}: duplicate recording id {rid!r}")
            cut = path.rfind(b"/")
            d, b = (path[:cut], path[cut + 1:]) if cut >= 0 else (b".", path)
            reco_idx[rid] = len(reco_dir)
            reco_dir.append(dir_idx.setdefault(d, len(dir_idx)))
            names += b
            name_off.append(len(names))
    log(f"[segment-index] {len(reco_dir):,} recordings in {len(dir_idx):,} dirs "
        f"({time.time() - t0:.0f}s)")

    # ---- segments ----
    seg_reco = array("i")
    seg_start = array("d")
    seg_dur = array("f")
    utts = bytearray()
    utt_off = array("q", [0])
    n_short = n_long = n_orphan = 0
    kept_sec = 0.0
    lo = min_duration - DURATION_EPS
    hi = None if max_duration is None else max_duration + DURATION_EPS

    def add(utt, ri, start, dur):
        nonlocal kept_sec
        seg_reco.append(ri)
        seg_start.append(start)
        seg_dur.append(dur)
        utts.extend(utt)
        utt_off.append(len(utts))
        kept_sec += dur

    if os.path.exists(segfile):
        source = "segments"
        with open(segfile, "rb") as f:
            for ln, line in enumerate(f, 1):
                p = line.split()
                if not p:
                    continue
                if len(p) != 4:
                    raise ValueError(f"{segfile}:{ln}: expected '<utt> <recording> <start> <end>'")
                ri = reco_idx.get(p[1])
                if ri is None:
                    n_orphan += 1
                    continue
                start, end = float(p[2]), float(p[3])
                dur = end - start
                if dur < lo:
                    n_short += 1
                elif hi is not None and dur > hi:
                    n_long += 1
                else:
                    add(p[0], ri, start, dur)
    elif os.path.exists(durfile):
        # no segments: one whole-file segment per recording, which only makes
        # sense when utterance and recording ids coincide (TTS-style dirs)
        source = "utt2dur (whole-file segments)"
        with open(durfile, "rb") as f:
            for ln, line in enumerate(f, 1):
                p = line.split()
                if not p:
                    continue
                if len(p) != 2:
                    raise ValueError(f"{durfile}:{ln}: expected '<utt> <duration>'")
                ri = reco_idx.get(p[0])
                if ri is None:
                    n_orphan += 1
                    continue
                dur = float(p[1])
                if dur < lo:
                    n_short += 1
                elif hi is not None and dur > hi:
                    n_long += 1
                else:
                    add(p[0], ri, 0.0, dur)
    else:
        raise FileNotFoundError(f"{data_dir} has neither `segments` nor `utt2dur`")

    if n_orphan:
        log(f"[segment-index] WARNING: {n_orphan:,} {source} rows name a recording missing from wav.scp; skipped")
    if not seg_reco:
        raise ValueError(f"no segments in {data_dir} survive min_duration={min_duration} max_duration={max_duration}")

    meta = {
        "version": INDEX_VERSION,
        "source": source,
        "segments": len(seg_reco),
        "hours": kept_sec / 3600,
        "recordings": len(reco_dir),
        "dirs": len(dir_idx),
        "dropped_short": n_short,
        "dropped_long": n_long,
        "orphans": n_orphan,
        "min_duration": min_duration,
        "max_duration": max_duration,
        "build_seconds": None,
    }

    # ---- write atomically: tmp dir, then rename ----
    parent = os.path.dirname(os.path.abspath(out_dir))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{out_dir}.tmp-{os.getpid()}-{random.getrandbits(32):08x}"
    os.makedirs(tmp)
    try:
        def save(name, buf, dtype):
            np.save(os.path.join(tmp, name), np.frombuffer(buf, dtype=dtype))

        save("reco_dir.npy", reco_dir, np.int32)
        save("reco_name_off.npy", name_off, np.int64)
        save("reco_name_blob.npy", bytes(names), np.uint8)
        save("seg_reco.npy", seg_reco, np.int32)
        save("seg_start.npy", seg_start, np.float64)
        save("seg_dur.npy", seg_dur, np.float32)
        save("utt_off.npy", utt_off, np.int64)
        save("utt_blob.npy", bytes(utts), np.uint8)
        dirs = [None] * len(dir_idx)
        for d, i in dir_idx.items():
            dirs[i] = d.decode("utf-8", "surrogateescape")
        with open(os.path.join(tmp, "dirs.json"), "w") as f:
            json.dump(dirs, f)
        meta["build_seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(tmp, "meta.json"), "w") as f:  # written last: marks completeness
            json.dump(meta, f, indent=1)
        try:
            os.rename(tmp, out_dir)
        except OSError:
            if not os.path.exists(os.path.join(out_dir, "meta.json")):
                raise
            shutil.rmtree(tmp, ignore_errors=True)  # another process won the race
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    log(f"[segment-index] {meta['segments']:,} segments / {meta['hours']:,.1f} h kept, "
        f"{n_short:,} shorter than {min_duration:g}s dropped"
        + (f", {n_long:,} longer than {max_duration:g}s dropped" if max_duration else "")
        + f" ({meta['build_seconds']}s) -> {out_dir}")
    return meta


class SegmentIndex:
    """Read-only view of a built index.

    in_memory=True reads the arrays into RAM (~1.3 GB for the 31.9k h corpus). Do it
    in the parent before DataLoader workers fork: numpy element reads never touch
    the pages, so every worker shares that one copy. in_memory=False memory-maps
    instead -- no up-front read, but on a cold page cache every random lookup is
    a page fault against the filesystem.

    Pickling (spawn workers) ships only the path; arrays reload in the child.
    """

    _ARRAYS = ("reco_dir", "reco_name_off", "reco_name_blob",
               "seg_reco", "seg_start", "seg_dur", "utt_off", "utt_blob")

    def __init__(self, path, in_memory=True):
        self.path = path
        self.in_memory = in_memory
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        self._arrays = None
        self._dirs = None

    def _open(self):
        if self._arrays is None:
            mode = None if self.in_memory else "r"
            self._arrays = {a: np.load(os.path.join(self.path, a + ".npy"), mmap_mode=mode)
                            for a in self._ARRAYS}
            with open(os.path.join(self.path, "dirs.json")) as f:
                self._dirs = json.load(f)
        return self._arrays

    def __getstate__(self):
        return {"path": self.path, "in_memory": self.in_memory, "meta": self.meta,
                "_arrays": None, "_dirs": None}

    def __len__(self):
        return self.meta["segments"]

    @property
    def durations(self):
        return self._open()["seg_dur"]

    def start(self, i):
        return float(self._open()["seg_start"][i])

    def duration(self, i):
        return float(self._open()["seg_dur"][i])

    @property
    def num_recordings(self):
        return int(len(self._open()["reco_dir"]))

    def recording_path(self, r):
        a = self._open()
        lo, hi = int(a["reco_name_off"][r]), int(a["reco_name_off"][r + 1])
        name = a["reco_name_blob"][lo:hi].tobytes().decode("utf-8", "surrogateescape")
        return self._dirs[int(a["reco_dir"][r])] + "/" + name

    def wav_path(self, i):
        return self.recording_path(int(self._open()["seg_reco"][i]))

    def utt_id(self, i):
        a = self._open()
        lo, hi = int(a["utt_off"][i]), int(a["utt_off"][i + 1])
        return a["utt_blob"][lo:hi].tobytes().decode("utf-8", "surrogateescape")


def load_or_build_index(data_dir, min_duration, max_duration=None, index_dir=None,
                        rebuild=False, wait_timeout=4 * 3600, in_memory=True, log=print):
    """Return the cached index for these files and filters, building it if needed.

    Under DDP only rank 0 builds; the other ranks wait for it. The key covers
    the source files' size and mtime, so editing the data dir invalidates it.
    """
    key, _ = _index_signature(data_dir, min_duration, max_duration)
    root = index_dir or os.path.join(data_dir, ".segment_index")
    path = os.path.join(root, key)
    done = os.path.join(path, "meta.json")
    rank, _ = dist_info()

    if rebuild and rank == 0 and os.path.exists(path):
        shutil.rmtree(path)
    if not os.path.exists(done):
        if rank == 0:
            log(f"[segment-index] building {path}")
            build_index(data_dir, path, min_duration, max_duration, log=log)
        else:
            t0 = time.time()
            log(f"[segment-index] rank {rank}: waiting for rank 0 to build {path}")
            while not os.path.exists(done):
                if time.time() - t0 > wait_timeout:
                    raise TimeoutError(f"rank {rank}: index {path} not built after {wait_timeout}s")
                time.sleep(5)
    return SegmentIndex(path, in_memory=in_memory)


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class SegmentDataset(Dataset):
    """One item = one random `segment_length` crop from inside one segment.

    Args:
      data_dir: Kaldi data dir with wav.scp and segments (or utt2dur).
      segment_length: crop length in samples at `codec_sample_rate`.
      codec_sample_rate: rate the codec trains at; `speech` is returned at it.
      featurizer: waveform(16 kHz) -> (feature, mask) for the semantic teacher.
      min_duration: shortest segment kept, seconds. Defaults to the crop length,
        so no item ever needs padding. Below that, a shorter segment is returned
        whole and zero-padded at the end (codec and teacher audio alike);
        `duration` counts only the real audio.
      max_duration: longest segment kept, seconds (None = no limit).
      index_dir: where the index cache lives (default <data_dir>/.segment_index).
      index_in_memory: read the index into RAM up front (shared by forked
        workers) rather than memory-mapping it. See SegmentIndex.
      local_mirror: root of a node-local copy of (some of) the audio, laid out
        as <local_mirror>/<full source path> -- see stage_local_audio.py. A
        recording found there is read locally, anything else from its source
        path. None, or a directory missing on this node, reads everything from
        the source.
      context_seconds: extra audio read on each side of the crop and fed to the
        resampler, then trimmed, so the crop carries no filter edge artefacts.
      max_retries: an unreadable file is logged and replaced by a random other
        segment; this many consecutive failures raise.
    """

    def __init__(self, data_dir, segment_length=76800, codec_sample_rate=24000,
                 featurizer=None, min_duration=None, max_duration=None,
                 index_dir=None, rebuild_index=False, index_in_memory=True,
                 local_mirror=None, feature_sample_rate=16000, context_seconds=0.05,
                 max_retries=10):
        self.data_dir = data_dir
        self.segment_length = int(segment_length)
        self.codec_sample_rate = int(codec_sample_rate)
        self.feature_sample_rate = int(feature_sample_rate)
        self.featurizer = featurizer
        self.context_seconds = context_seconds
        self.max_retries = max_retries

        feat_len = self.segment_length * self.feature_sample_rate / self.codec_sample_rate
        if feat_len != int(feat_len):
            raise ValueError(
                f"segment_length={segment_length} at {codec_sample_rate} Hz is not a whole "
                f"number of samples at {feature_sample_rate} Hz")
        self.feature_length = int(feat_len)
        self.segment_seconds = self.segment_length / self.codec_sample_rate
        if min_duration is None:
            min_duration = default_min_duration(self.segment_length, self.codec_sample_rate)

        self.index = load_or_build_index(data_dir, min_duration, max_duration,
                                         index_dir=index_dir, rebuild=rebuild_index,
                                         in_memory=index_in_memory)
        if index_in_memory:
            t = time.time()
            self.index._open()  # now, in the parent, so forked workers share it
            print(f"[SegmentDataset] index loaded into memory in {time.time() - t:.1f}s", flush=True)
        self._resamplers = {}
        self._geometry = {}
        self._n_failures = 0
        self._n_local_failures = 0
        self._stats = None
        self.local_mirror = self._check_mirror(local_mirror)

    def __len__(self):
        return len(self.index)

    @staticmethod
    def _check_mirror(mirror):
        if not mirror or str(mirror).lower() == "none":
            return None
        host = os.uname().nodename
        if not os.path.isdir(mirror):
            print(f"[SegmentDataset] WARNING: local_mirror {mirror} does not exist on {host}; "
                  f"reading all audio from its source paths", flush=True)
            return None
        meta_file = os.path.join(mirror, "STAGING_META.json")
        try:
            with open(meta_file) as f:
                m = json.load(f)
            print(f"[SegmentDataset] local mirror {mirror} on {host}: {m.get('files', 0):,} recordings, "
                  f"{m.get('bytes', 0) / 1e9:,.0f} GB, ~{100 * m.get('share_of_reads', 0):.0f}% of reads, "
                  f"staging {'complete' if m.get('complete') else 'INCOMPLETE'}", flush=True)
        except (OSError, ValueError):
            print(f"[SegmentDataset] local mirror {mirror} on {host} (no {os.path.basename(meta_file)}; "
                  f"recordings missing from it are read from source)", flush=True)
        return mirror.rstrip("/")

    def _open_audio(self, path):
        """Open the local copy when there is one; any problem with it falls back to the source."""
        if self.local_mirror is not None:
            local = mirror_path(self.local_mirror, path)
            if os.path.exists(local):
                try:
                    return sf.SoundFile(local), True
                except Exception as e:
                    self._n_local_failures += 1
                    if self._n_local_failures <= 20:
                        print(f"[SegmentDataset pid={os.getpid()}] local copy {local} unreadable ({e!r}); "
                              f"using {path}", file=sys.stderr, flush=True)
        return sf.SoundFile(path), False

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_resamplers"] = {}  # rebuilt lazily in each worker
        return state

    # ---- sample-rate geometry ----
    def _geom(self, sr):
        """Per source rate: (grid, crop, context) in source samples.

        `grid` is the smallest source length that maps to a whole number of
        samples at both target rates. Every length handed to the resampler is a
        multiple of it, so output lengths and trim offsets are exact and the
        codec crop and the 16 kHz teacher crop cover the same instant.
        """
        g = self._geometry.get(sr)
        if g is None:
            s1 = sr // math.gcd(sr, self.codec_sample_rate)
            s2 = sr // math.gcd(sr, self.feature_sample_rate)
            grid = s1 * s2 // math.gcd(s1, s2)
            crop = self.segment_length * sr // self.codec_sample_rate
            crop -= crop % grid
            ctx = math.ceil(self.context_seconds * sr / grid) * grid
            g = self._geometry[sr] = (grid, crop, ctx)
        return g

    def _resample(self, wav, sr, target_sr, left, n, out_len):
        if sr != target_sr:
            key = (sr, target_sr)
            rs = self._resamplers.get(key)
            if rs is None:
                rs = self._resamplers[key] = torchaudio.transforms.Resample(sr, target_sr)
            wav = rs(wav)
        a = left * target_sr // sr
        m = n * target_sr // sr
        y = wav[..., a:a + m]
        if y.shape[-1] < out_len:
            y = torch.nn.functional.pad(y, (0, out_len - y.shape[-1]))
        # owned storage: a view here would pin the whole read buffer in the batch
        return y[..., :out_len].clone()

    # ---- loading ----
    def _load(self, idx):
        c0 = time.process_time()
        t0 = time.time()
        path = self.index.wav_path(idx)
        start, dur = self.index.start(idx), self.index.duration(idx)
        uttid = self.index.utt_id(idx)
        t1, c1 = time.time(), time.process_time()

        f, local = self._open_audio(path)
        with f:
            sr, total, channels = f.samplerate, f.frames, f.channels
            grid, need, ctx = self._geom(sr)
            seg0 = min(int(round(start * sr)), total)
            seg1 = min(int(round((start + dur) * sr)), total)
            avail = seg1 - seg0
            # float rounding of start/end can leave a segment a few samples
            # short of the crop; borrow them from just past its end if the file has them
            if avail < need <= total - seg0 and need - avail <= int(0.01 * sr):
                avail = need
            if avail >= need:
                off = seg0 + random.randint(0, avail - need)
                n = need
            else:
                off = seg0
                n = avail - avail % grid
            if n <= 0:
                raise ValueError(f"segment {idx} has no audio inside {path} "
                                 f"(start={start:.3f}s dur={dur:.3f}s, file {total / sr:.3f}s)")
            left = min(ctx, off)
            left -= left % grid
            right = min(ctx, total - off - n)
            right -= right % grid
            f.seek(off - left)
            x = f.read(left + n + right, dtype="float32", always_2d=True)

        got, wanted = x.shape[0], left + n + right
        if got < wanted:  # header over-reports frames (truncated file)
            n = min(n, got - left)
            n -= n % grid
            if n <= 0:
                raise ValueError(f"short read from {path}: {got} of {wanted} frames")
            x = x[: left + n]
        t2, c2 = time.time(), time.process_time()

        mono = x.mean(axis=1) if channels > 1 else x[:, 0]
        wav = torch.from_numpy(np.ascontiguousarray(mono))[None]  # (1, T)

        speech = self._resample(wav, sr, self.codec_sample_rate, left, n, self.segment_length)
        wav_16k = self._resample(wav, sr, self.feature_sample_rate, left, n, self.feature_length)

        if self.featurizer is not None:
            speech_feat, speech_feat_mask = self.featurizer(wav_16k)
        else:
            speech_feat = speech_feat_mask = None

        return {
            "uttid": uttid,
            "speech": speech,
            "sample_rate": self.codec_sample_rate,
            "text": None,
            "speech_feat": speech_feat,
            "speech_feat_mask": speech_feat_mask,
            "speaker": None,
            # seconds of real audio in this crop -- what the trainer's
            # Data/duration metric should count, not the whole segment
            "duration": n / sr,
            "load_audio_time": t2 - t1,          # open + seek + read
            "index_time": t1 - t0,
            "prep_time": time.time() - t2,       # downmix, resample x2, featurizer
            # CPU seconds for the same phases: wall >> cpu in io means waiting on
            # the filesystem; wall >> cpu in prep means waiting for a CPU
            "io_cpu_time": c2 - c1,
            "prep_cpu_time": time.process_time() - c2,
            "index_cpu_time": c1 - c0,
            "source_sample_rate": sr,
            "crop_start": off / sr,
            "local": local,                      # read from the node-local mirror
        }

    def __getitem__(self, idx):
        idx = int(idx)
        last = None
        for _ in range(self.max_retries + 1):
            try:
                item = self._load(idx)
                if STATS_EVERY:
                    self._record(item)
                return item
            except Exception as e:  # unreadable/corrupt file: log and draw another
                last = e
                self._report_failure(idx, e)
                idx = random.randrange(len(self))
        raise RuntimeError(f"{self.max_retries + 1} consecutive segments failed to load") from last

    def __getitems__(self, indices):
        return [self.__getitem__(i) for i in indices]

    def _record(self, item):
        st = self._stats
        if st is None or st["pid"] != os.getpid():  # fresh counters in each worker
            st = self._stats = {"pid": os.getpid(), "n": 0, "t": time.time(), "io_max": 0.0, "local": 0,
                                "index": 0.0, "io": 0.0, "prep": 0.0,
                                "index_cpu": 0.0, "io_cpu": 0.0, "prep_cpu": 0.0}
        st["n"] += 1
        for k, key in (("index", "index_time"), ("io", "load_audio_time"), ("prep", "prep_time"),
                       ("index_cpu", "index_cpu_time"), ("io_cpu", "io_cpu_time"),
                       ("prep_cpu", "prep_cpu_time")):
            st[k] += item[key]
        st["io_max"] = max(st["io_max"], item["load_audio_time"])
        st["local"] += item["local"]
        if st["n"] >= STATS_EVERY:
            now, n = time.time(), st["n"]
            ms = lambda k: 1000 * st[k] / n  # noqa: E731
            try:
                cpus = len(os.sched_getaffinity(0))
            except AttributeError:
                cpus = os.cpu_count()
            print(f"[SegmentDataset stats pid={st['pid']} cpus={cpus} load={os.getloadavg()[0]:.1f}] "
                  f"{n} items in {now - st['t']:.1f}s: wall/cpu ms per item -- "
                  f"index {ms('index'):.2f}/{ms('index_cpu'):.2f}, io {ms('io'):.1f}/{ms('io_cpu'):.1f} "
                  f"(max {1000 * st['io_max']:.0f}), prep {ms('prep'):.1f}/{ms('prep_cpu'):.1f}, "
                  f"local {100 * st['local'] / n:.0f}%",
                  file=sys.stderr, flush=True)
            self._stats = None

    def _report_failure(self, idx, err):
        self._n_failures += 1
        n = self._n_failures
        if n <= 20 or n % 1000 == 0:
            try:
                where = self.index.wav_path(idx)
            except Exception:
                where = "?"
            print(f"[SegmentDataset pid={os.getpid()}] segment {idx} ({where}) failed: {err!r}; "
                  f"drawing another (failure #{n} in this process)", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# sampler
# --------------------------------------------------------------------------- #
class SegmentSampler(Sampler):
    """Rank-aware sampler over a SegmentDataset.

    mode="duration": draws with replacement, P(segment) proportional to its
      duration, so every second of audio is equally likely to be trained on.
      Each rank draws its own independent stream.
    mode="uniform": one shared permutation per epoch, sharded across ranks
      (disjoint), each segment once per epoch.

    The epoch advances on every __iter__; the trainer also calls set_epoch
    before each epoch, so a resumed run picks up its checkpoint's epoch, and
    set_start to skip the part of that epoch it already trained on. The stream
    depends on (seed, epoch, rank, world_size), so it continues exactly only
    on the same number of GPUs.
    """

    def __init__(self, dataset, mode="duration", num_samples=None, seed=0,
                 max_weight_seconds=None, rank=None, world_size=None, chunk=1 << 20):
        if mode not in ("duration", "uniform"):
            raise ValueError(f"mode must be 'duration' or 'uniform', got {mode!r}")
        r, w = dist_info()
        self.rank = r if rank is None else rank
        self.world_size = w if world_size is None else world_size
        self.mode = mode
        self.seed = seed
        self.n = len(dataset)
        self.num_samples = int(num_samples) if num_samples else math.ceil(self.n / self.world_size)
        self.chunk = chunk
        self.epoch = 0
        self._start = 0
        self._cdf = None
        if mode == "duration":
            weights = np.asarray(dataset.index.durations, dtype=np.float64)
            if max_weight_seconds is not None:
                weights = np.minimum(weights, max_weight_seconds)
            cdf = np.cumsum(weights)
            self._cdf = cdf / cdf[-1]
        print(f"[SegmentSampler] rank {self.rank}/{self.world_size}: mode={mode} "
              f"segments={self.n:,} samples/epoch={self.num_samples:,} seed={seed}", flush=True)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def set_start(self, start):
        """Skip the first `start` samples of the next epoch's stream (once)."""
        if not 0 <= start <= self.num_samples:
            raise ValueError(f"start={start} outside [0, {self.num_samples}]")
        self._start = int(start)

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        epoch = self.epoch
        self.epoch += 1
        start, self._start = self._start, 0
        if self.mode == "duration":
            rng = np.random.default_rng([self.seed, epoch, self.rank])
            left = self.num_samples
            while left > 0:
                k = min(self.chunk, left)
                # draw the skipped samples too, so the rest of the stream is the same
                u = rng.random(k)
                left -= k
                if start >= k:
                    start -= k
                    continue
                idx = np.searchsorted(self._cdf, u[start:], side="right")
                start = 0
                np.minimum(idx, self.n - 1, out=idx)
                yield from idx.tolist()
        else:
            perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
            shard = perm[self.rank::self.world_size]
            if len(shard) < self.num_samples:  # equal length on every rank
                shard = np.concatenate([shard, perm[: self.num_samples - len(shard)]])
            yield from shard[start: self.num_samples].tolist()


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #
class TimedLoader:
    """Wraps a DataLoader and, every `every` batches, prints how long the
    consumer waited for each batch and how long it held each one before asking
    for the next -- i.e. data wait vs. training step, without touching the
    trainer. Used only when SEGMENT_DATASET_STATS is set."""

    def __init__(self, loader, every=50):
        self.loader = loader
        self.every = every

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        rank, _ = dist_info()
        it = iter(self.loader)
        wait, step = [], []
        handed_out = None
        while True:
            t = time.time()
            if handed_out is not None:
                step.append(t - handed_out)
                if SLOW_STEP_MS and step[-1] * 1000 >= SLOW_STEP_MS:
                    print(f"[TimedLoader rank {rank}] slow step {step[-1] * 1000:.0f} ms "
                          f"from {handed_out:.3f} to {t:.3f}", file=sys.stderr, flush=True)
            try:
                batch = next(it)
            except StopIteration:
                return
            now = time.time()
            wait.append(now - t)
            if len(step) >= self.every:
                w, s_ = np.array(wait[-len(step):]) * 1000, np.array(step) * 1000
                print(f"[TimedLoader rank {rank}] last {len(s_)} steps: data wait ms "
                      f"p50 {np.percentile(w, 50):.0f} p90 {np.percentile(w, 90):.0f} max {w.max():.0f} "
                      f"mean {w.mean():.0f} | step ms p50 {np.percentile(s_, 50):.0f} "
                      f"p90 {np.percentile(s_, 90):.0f} max {s_.max():.0f} mean {s_.mean():.0f}",
                      file=sys.stderr, flush=True)
                wait, step = [], []
            handed_out = time.time()
            yield batch


# --------------------------------------------------------------------------- #
# hydra entry point
# --------------------------------------------------------------------------- #
def build_dataloader(dataset, batch_size, num_workers=8, sampling="duration",
                     num_samples=None, seed=0, max_weight_seconds=None,
                     pin_memory=False, drop_last=True, prefetch_factor=4,
                     persistent_workers=False):
    sampler = SegmentSampler(dataset, mode=sampling, num_samples=num_samples, seed=seed,
                             max_weight_seconds=max_weight_seconds)
    extra = {}
    if num_workers > 0:
        extra = {"prefetch_factor": prefetch_factor, "persistent_workers": persistent_workers}
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                        num_workers=num_workers, collate_fn=collate_fn,
                        pin_memory=pin_memory, drop_last=drop_last, **extra)
    return TimedLoader(loader) if STATS_EVERY else loader
