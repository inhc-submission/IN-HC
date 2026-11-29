"""Copy long recordings onto node-local disk so training reads them locally.

Reading long recordings over a network filesystem can starve the loader. This
copies recordings with at least `min_seconds` of audio into a mirror on local
disk (e.g. a local NVMe drive), laid out as <mirror>/<full source path>, which is where
SegmentDataset(local_mirror=...) looks before falling back to the source.

Selection uses the same segment index training does. Only recordings whose
segments reach at least `prefilter_ratio * min_seconds` are considered, and their
audio length comes from file size and their directory's byte rate (see
select_recordings) rather than opening every file over the network.

Copies are resumable and safe to interrupt: each file is written to a .part
name, flushed to disk, checked against the source size and only then renamed
into place, with the source mtime kept. A copy whose size and mtime match its
source is skipped. Page cache for both copies is dropped as it goes, so staging
does not crowd memory on a shared node. Once a run completes, a rerun with the
same index and threshold is a no-op unless --verify is given.
"""
import json
import os
import shutil
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import soundfile as sf

from hybridcodec.dataset.segment_dataset import mirror_path

META = "STAGING_META.json"
_CHUNK = 64 << 20


def _nearest_existing(path):
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return path


# bytes per sample for constant-bitrate PCM subtypes; anything else is read file by file
_BYTES_PER_SAMPLE = {"PCM_U8": 1, "PCM_S8": 1, "PCM_16": 2, "PCM_24": 3, "PCM_32": 4, "FLOAT": 4, "DOUBLE": 8}


def select_recordings(index, min_seconds, prefilter_ratio=1 / 3, workers=32, headers_per_dir=3, log=print):
    """Recordings with >= min_seconds of audio, most-read first.

    Opening a file over a network filesystem costs ~100x a stat, so durations come from file
    size: a few WAV headers per directory give that directory's byte rate and
    header size, and every file is size / rate. A directory whose sampled
    headers disagree, or that is not plain PCM, has every header read. For PCM
    WAV the estimate can only run long (trailing chunks), so no qualifying file
    is missed; a borderline file just under the threshold may be included.

    Returns a list of dicts: reco, path, size, seconds, share (fraction of
    training reads that land in this recording under duration weighting).
    """
    a = index._open()
    n = index.num_recordings
    seg_reco = np.asarray(a["seg_reco"])
    seg_dur = np.asarray(a["seg_dur"], dtype=np.float64)
    reach = np.zeros(n)
    np.maximum.at(reach, seg_reco, np.asarray(a["seg_start"]) + seg_dur)
    share = np.bincount(seg_reco, weights=seg_dur, minlength=n)
    share /= share.sum()
    cand = np.flatnonzero(reach >= prefilter_ratio * min_seconds)
    paths = [index.recording_path(int(r)) for r in cand]
    log(f"[stage] {len(cand):,} recordings have segments reaching >= {prefilter_ratio * min_seconds:.0f}s; "
        f"sizing them")

    def size(p):
        try:
            return os.path.getsize(p)
        except OSError:
            return -1

    with ThreadPoolExecutor(workers) as ex:
        sizes = np.array(list(ex.map(size, paths)), dtype=np.int64)

    def header(i):
        """(bytes per second or None if not constant-rate PCM, header bytes, exact seconds) or exception."""
        try:
            info = sf.info(paths[i])
            secs = info.frames / info.samplerate
            bps = _BYTES_PER_SAMPLE.get(info.subtype)
            if bps is None or info.format != "WAV":
                return None, 0, secs
            rate = info.samplerate * info.channels * bps
            return rate, int(sizes[i]) - info.frames * info.channels * bps, secs
        except Exception as e:
            return e

    by_dir = {}
    for i, p in enumerate(paths):
        if sizes[i] >= 0:
            by_dir.setdefault(os.path.dirname(p), []).append(i)
    rng = np.random.default_rng(0)
    sampled = [(d, int(i)) for d, ids in by_dir.items()
               for i in rng.choice(ids, size=min(headers_per_dir, len(ids)), replace=False)]
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda di: (di[0], di[1], header(di[1])), sampled))

    seconds = np.full(len(paths), np.nan)
    per_dir = {}
    for d, i, r in results:
        per_dir.setdefault(d, []).append(r)
        if not isinstance(r, Exception):
            seconds[i] = r[2]
    exact_dirs = []
    for d, ids in by_dir.items():
        rs = [r for r in per_dir[d] if not isinstance(r, Exception)]
        rates = {r[0] for r in rs}
        if rs and len(rates) == 1 and None not in rates:
            # header sizes differ by a few bytes (optional chunks): ~ms of audio, so take the median
            rate, hdr = rs[0][0], int(np.median([r[1] for r in rs]))
            ids = np.asarray(ids)
            est = (sizes[ids] - hdr) / rate
            seconds[ids] = np.where(np.isnan(seconds[ids]), est, seconds[ids])
        else:
            exact_dirs.append(d)
    exact_ids = [i for d in exact_dirs for i in by_dir[d] if np.isnan(seconds[i])]
    bad = [(paths[i], "missing") for i in np.flatnonzero(sizes < 0)]
    with ThreadPoolExecutor(workers) as ex:
        for i, r in zip(exact_ids, ex.map(header, exact_ids)):
            if isinstance(r, Exception):
                bad.append((paths[i], repr(r)))
            else:
                seconds[i] = r[2]
    bad += [(paths[i], repr(r)) for d, i, r in results if isinstance(r, Exception)]
    log(f"[stage] {len(by_dir):,} directories: byte rate from {len(sampled):,} sampled headers; "
        f"{len(exact_dirs)} with mixed or non-PCM formats had all {len(exact_ids):,} headers read")

    picked = [{"reco": int(cand[i]), "path": paths[i], "size": int(sizes[i]), "seconds": float(seconds[i]),
               "share": float(share[cand[i]])}
              for i in np.flatnonzero(np.nan_to_num(seconds, nan=-1.0) >= min_seconds)]
    for p, e in bad[:5]:
        log(f"[stage] WARNING: cannot read {p}: {e}")
    if bad:
        log(f"[stage] WARNING: {len(bad)} candidate recordings unreadable, not staged")
    picked.sort(key=lambda d: -d["share"] / max(d["size"], 1))  # most reads per byte first
    return picked


def _copy(src, dst):
    st = os.stat(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f"{dst}.part-{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}"
    try:
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            off = 0
            while off < st.st_size:
                try:
                    sent = os.sendfile(fo.fileno(), fi.fileno(), off, min(_CHUNK, st.st_size - off))
                except OSError:
                    fi.seek(off)
                    buf = fi.read(min(_CHUNK, st.st_size - off))
                    sent = fo.write(buf)
                if sent == 0:
                    break
                off += sent
            fo.flush()
            os.fdatasync(fo.fileno())
            os.posix_fadvise(fo.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.posix_fadvise(fi.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if off != st.st_size or os.path.getsize(tmp) != st.st_size:
            raise IOError(f"copied {off} of {st.st_size} bytes")
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(tmp, dst)
        return st.st_size
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _up_to_date(src_size, src_mtime_ns, dst):
    try:
        st = os.stat(dst)
    except OSError:
        return False
    return st.st_size == src_size and abs(st.st_mtime_ns - src_mtime_ns) < 1_000_000_000


def stage(index, mirror, min_seconds, workers=32, reserve_gb=500.0, dry_run=False, verify=False,
          prefilter_ratio=1 / 3, progress_every=30.0, log=print):
    """Copy recordings with >= min_seconds of audio into `mirror`. Returns the metadata dict."""
    host = socket.gethostname()
    criterion = {"index": os.path.basename(index.path), "min_recording_seconds": min_seconds,
                 "selection": "size-per-dir-byte-rate"}
    meta_file = os.path.join(mirror, META)
    if not verify and not dry_run and os.path.exists(meta_file):
        with open(meta_file) as f:
            old = json.load(f)
        if old.get("complete") and old.get("criterion") == criterion and old.get("host") == host:
            log(f"[stage] {mirror} already holds {old['files']:,} recordings ({old['bytes'] / 1e9:,.0f} GB) "
                f"for this index and threshold; nothing to do (--verify to re-check)")
            return old

    t0 = time.time()
    picked = select_recordings(index, min_seconds, prefilter_ratio=prefilter_ratio, workers=workers, log=log)
    total = sum(d["size"] for d in picked)
    share = sum(d["share"] for d in picked)
    log(f"[stage] {len(picked):,} recordings >= {min_seconds:g}s: {total / 1e9:,.1f} GB, "
        f"{100 * share:.1f}% of training reads")

    def needs(d):
        st = os.stat(d["path"])
        return None if _up_to_date(st.st_size, st.st_mtime_ns, mirror_path(mirror, d["path"])) else d

    with ThreadPoolExecutor(workers) as ex:
        todo = [d for d in ex.map(needs, picked) if d is not None]
    need = sum(d["size"] for d in todo)
    free = shutil.disk_usage(_nearest_existing(mirror)).free
    log(f"[stage] {len(picked) - len(todo):,} already present; {len(todo):,} to copy ({need / 1e9:,.1f} GB); "
        f"{free / 1e9:,.0f} GB free at {_nearest_existing(mirror)}")
    if need > free - reserve_gb * 1e9:
        raise RuntimeError(f"copying {need / 1e9:,.0f} GB would leave less than {reserve_gb:g} GB free "
                           f"({free / 1e9:,.0f} GB free now)")

    meta = {"host": host, "mirror": mirror, "criterion": criterion, "files": len(picked), "bytes": total,
            "share_of_reads": share, "complete": False, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if dry_run:
        log("[stage] dry run: nothing copied")
        return meta

    os.makedirs(mirror, exist_ok=True)
    with open(meta_file + ".tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(meta_file + ".tmp", meta_file)

    done_files = done_bytes = 0
    failures = []
    last = t_copy = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_copy, d["path"], mirror_path(mirror, d["path"])): d for d in todo}
        for fut in as_completed(futs):
            d = futs[fut]
            try:
                done_bytes += fut.result()
                done_files += 1
            except Exception as e:
                failures.append((d["path"], repr(e)))
                if len(failures) <= 10:
                    log(f"[stage] FAILED {d['path']}: {e!r}")
            now = time.time()
            if now - last >= progress_every:
                rate = done_bytes / max(now - t_copy, 1e-9)
                eta = (need - done_bytes) / max(rate, 1)
                log(f"[stage] {done_files:,}/{len(todo):,} files, {done_bytes / 1e9:,.1f}/{need / 1e9:,.1f} GB, "
                    f"{rate / 1e6:,.0f} MB/s, ETA {eta / 60:.0f} min")
                last = now

    meta.update({"complete": not failures, "copied_files": done_files, "copied_bytes": done_bytes,
                 "failed": len(failures), "seconds": round(time.time() - t0),
                 "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(meta_file + ".tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(meta_file + ".tmp", meta_file)
    if failures:
        with open(os.path.join(mirror, "STAGING_FAILURES.tsv"), "w") as f:
            f.writelines(f"{p}\t{e}\n" for p, e in failures)
    log(f"[stage] copied {done_files:,} files ({done_bytes / 1e9:,.1f} GB) in {time.time() - t_copy:.0f}s"
        + (f"; {len(failures)} FAILED (see STAGING_FAILURES.tsv; those are read from source)" if failures else ""))
    return meta
