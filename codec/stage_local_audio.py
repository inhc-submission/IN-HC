"""Copy long recordings to node-local disk before training.

Reads its settings from a data config, so staging and training cannot disagree
about which index or mirror is in use:

    DATA_DIR=<kaldi dir> python stage_local_audio.py --data-config hybridcodec/conf/data/segments.yaml --mirror <local dir>
    python stage_local_audio.py --data-config ... --dry-run        # sizes only
    python stage_local_audio.py --data-config ... --verify         # re-check every copy

Run it on the node that will train: the mirror (e.g. a local NVMe drive) is local to it.
run_train.sh does this automatically for arms listed in STAGE_DATA (arms.sh).
"""
import argparse
import sys

from omegaconf import OmegaConf

from hybridcodec.dataset.local_staging import stage
from hybridcodec.dataset.segment_dataset import default_min_duration, load_or_build_index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-config", required=True)
    ap.add_argument("--mirror", help="override local_staging.mirror")
    ap.add_argument("--min-seconds", type=float, help="override local_staging.min_recording_seconds")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--reserve-gb", type=float, default=500.0, help="refuse to leave less than this free")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.data_config)
    ds, st = cfg.dataset, cfg.local_staging
    mirror = args.mirror or st.mirror
    min_seconds = args.min_seconds if args.min_seconds is not None else float(st.min_recording_seconds)
    min_dur = ds.get("min_duration")
    if min_dur is None:
        min_dur = default_min_duration(ds.segment_length, ds.codec_sample_rate)

    def log(msg):  # flush: this usually writes to a log file that is watched while it runs
        print(msg, flush=True)

    index = load_or_build_index(cfg.data_dir, min_dur, ds.get("max_duration"),
                                index_dir=ds.get("index_dir"), in_memory=True, log=log)
    meta = stage(index, mirror, min_seconds, workers=args.workers, reserve_gb=args.reserve_gb,
                 dry_run=args.dry_run, verify=args.verify, log=log)
    # 3 = some copies failed: training still works, those recordings come from source
    sys.exit(0 if args.dry_run or meta.get("complete") else 3)


if __name__ == "__main__":
    main()
