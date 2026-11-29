"""Build (or check) the segment index SegmentDataset trains from.

The dataset builds it on first use too, but under DDP the other ranks then sit
idle while rank 0 parses millions of lines. Run this once beforehand, with the
same segment_length / codec_sample_rate / duration limits as the data config:

    python build_segment_index.py --data-dir <data_dir> --min-duration 1.0

An index is cached under <data-dir>/.segment_index/<key>/, where the key covers
the source files' size and mtime plus the duration limits -- re-running is a
no-op until any of those change.
"""
import argparse
import json
import time

from hybridcodec.dataset.segment_dataset import default_min_duration, load_or_build_index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--segment-length", type=int, default=76800, help="crop length in samples (default 3.2 s @ 24 kHz)")
    ap.add_argument("--codec-sample-rate", type=int, default=24000)
    ap.add_argument("--min-duration", type=float, default=1.0,
                    help="shortest segment kept, seconds (default 1.0, as in the IN-HC data configs; "
                         "pass a negative value to use the crop length)")
    ap.add_argument("--max-duration", type=float, default=None, help="longest segment kept, seconds")
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    min_dur = args.min_duration
    if min_dur is None or min_dur < 0:
        min_dur = default_min_duration(args.segment_length, args.codec_sample_rate)

    t0 = time.time()
    index = load_or_build_index(args.data_dir, min_dur, args.max_duration,
                                index_dir=args.index_dir, rebuild=args.rebuild)
    print(f"index: {index.path}  (ready in {time.time() - t0:.1f}s)")
    print(json.dumps(index.meta, indent=1))


if __name__ == "__main__":
    main()
