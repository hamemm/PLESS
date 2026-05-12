"""
Usage:
    python enhance_dataset.py <input_dir> <output_dir>
"""

import os
import sys
import h5py
from tqdm import tqdm

from enhance import enhance_label, fill_unlabeled_bg


def process(in_path, out_path):
    with h5py.File(in_path, 'r') as f:
        image    = f['image'][:]
        scribble = f['scribble'][:]
        label    = f['label'][:]

    img_int = (image * 255).astype(int)
    enh     = enhance_label(img_int, scribble, ignore_label=4)
    enh     = fill_unlabeled_bg(enh)

    with h5py.File(out_path, 'w') as f:
        f.create_dataset('image',    data=image, compression='gzip')
        f.create_dataset('label',    data=label, compression='gzip')
        f.create_dataset('scribble', data=enh,   compression='gzip')


def main():
    if len(sys.argv) != 3:
        print("Usage: python enhance_dataset.py <input_dir> <output_dir>")
        sys.exit(1)

    in_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(f for f in os.listdir(in_dir) if f.endswith('.h5'))
    if not files:
        print(f"No .h5 files found in {in_dir}")
        sys.exit(1)

    skipped = sum(1 for f in files if os.path.exists(os.path.join(out_dir, f)))
    print(f"Found {len(files)} files  ({skipped} already done, skipping)")

    for fname in tqdm(files):
        out_path = os.path.join(out_dir, fname)
        if os.path.exists(out_path):
            continue
        process(os.path.join(in_dir, fname), out_path)


if __name__ == '__main__':
    main()
