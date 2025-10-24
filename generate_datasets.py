import os
import re
import argparse
import shutil
from typing import List, Tuple

import numpy as np
from tqdm import tqdm

from GenerateIP import generate_packing_IP
from IP import IP


def parse_dists(dist_str: str) -> List[Tuple[int, int, str]]:
    dists = []
    tokens = [t.strip() for t in dist_str.split(',') if t.strip()]
    for tok in tokens:
        nums = re.findall(r"\d+", tok)
        if len(nums) < 2:
            print(f"[warn] Could not parse distribution token '{tok}', skipping.")
            continue
        m, n = int(nums[0]), int(nums[1])
        label = f"m{m}_n{n}"
        dists.append((m, n, label))
    return dists


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_instance(A: np.ndarray, b: np.ndarray, c: np.ndarray, out_path: str):
    np.savez(out_path, A=A, b=b, c=c)


def generate_split_for_dist(m: int, n: int, root: str, num_train: int, num_test: int, seed: int, overwrite: bool, use_tqdm: bool = False):
    label = f"m{m}_n{n}"
    dist_root = os.path.join(root, label)
    train_dir = os.path.join(dist_root, 'train')
    test_dir = os.path.join(dist_root, 'test')

    ensure_dir(train_dir)
    ensure_dir(test_dir)

    # Train split
    train_iter = range(1, num_train + 1)
    if use_tqdm:
        train_iter = tqdm(train_iter, desc=f"Gen train m{m}_n{n}", unit="inst")
    for i in train_iter:
        out = os.path.join(train_dir, f'instance_{i}.npz')
        if not overwrite and os.path.exists(out):
            continue
        np.random.seed(seed + 17 * i)
        A, b, c = generate_packing_IP(m=m, n=n)
        save_instance(A, b, c, out)

    # Test split
    test_iter = range(1, num_test + 1)
    if use_tqdm:
        test_iter = tqdm(test_iter, desc=f"Gen test  m{m}_n{n}", unit="inst")
    for i in test_iter:
        out = os.path.join(test_dir, f'instance_{i}.npz')
        if not overwrite and os.path.exists(out):
            continue
        np.random.seed(seed + 12345 + 19 * i)
        A, b, c = generate_packing_IP(m=m, n=n)
        save_instance(A, b, c, out)

    print(f"[ok] Generated {label}: train={num_train}, test={num_test} under {dist_root}")


def try_copy_existing_default(root: str, target_label: str):
    legacy_train = os.path.join(root, 'train')
    legacy_test = os.path.join(root, 'test')
    if not (os.path.isdir(legacy_train) and os.path.isdir(legacy_test)):
        return False

    sample = None
    for f in os.listdir(legacy_train):
        if f.endswith('.npz'):
            sample = os.path.join(legacy_train, f)
            break
    if sample is None:
        return False

    with np.load(sample) as d:
        A = d['A']
    m, n = A.shape
    inferred_label = f"m{m}_n{n}"
    if inferred_label != target_label:
        return False

    dest_train = os.path.join(root, inferred_label, 'train')
    dest_test = os.path.join(root, inferred_label, 'test')
    ensure_dir(dest_train)
    ensure_dir(dest_test)

    for src_dir, dst_dir in [(legacy_train, dest_train), (legacy_test, dest_test)]:
        for f in os.listdir(src_dir):
            if not f.endswith('.npz'):
                continue
            src = os.path.join(src_dir, f)
            dst = os.path.join(dst_dir, f)
            if os.path.exists(dst):
                continue
            shutil.copy2(src, dst)

    print(f"[ok] Copied legacy data/train,test into {os.path.join(root, inferred_label)} (kept originals)")
    return True


def build_mlp_training_data_across_dists(
    dists: List[Tuple[int, int, str]],
    data_root: str,
    max_instances_per_dist: int,
    cuts_per_instance: int,
    out_label: str = None,
    out_path: str = None,
    eps: float = 1e-9,
    use_tqdm: bool = False,
):
    rng = np.random.default_rng(12345)

    X_all = []
    y_all = []

    for (m, n, label) in dists:
        train_dir = os.path.join(data_root, label, 'train')
        if not os.path.isdir(train_dir):
            print(f"[warn] Train dir missing for {label}: {train_dir}. Skipping this distribution.")
            continue

        files = sorted([os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith('.npz')])
        if not files:
            print(f"[warn] No .npz files under {train_dir}. Skipping {label}.")
            continue

        use_files = files[:max_instances_per_dist] if max_instances_per_dist > 0 else files
        print(f"[info] Labeling {label}: using {len(use_files)} training instances.")

        inst_iter = use_files
        if use_tqdm:
            inst_iter = tqdm(use_files, desc=f"Label {label}", unit="inst")

        for idx, inst_path in enumerate(inst_iter, 1):
            try:
                data = np.load(inst_path)
                A, b, c = data['A'], data['b'], data['c']
            except Exception as e:
                print(f"[warn] Failed to load {inst_path}: {e}. Skipping instance.")
                continue

            ip = IP(A, b, c, L=[0]*A.shape[1], U=[np.inf]*A.shape[1])

            try:
                z_LP0 = ip.get_tableau()['optimal_value']
            except Exception as e:
                print(f"[warn] LP solve failed for {inst_path}: {e}. Skipping instance.")
                continue

            try:
                stats = ip.solve_milp()
                if not stats or 'obj_val' not in stats:
                    print(f"[warn] MILP solve returned no obj for {inst_path}. Skipping instance.")
                    continue
                z_IP = stats['obj_val']
            except Exception as e:
                print(f"[warn] MILP solve failed for {inst_path}: {e}. Skipping instance.")
                continue

            gap = max(z_LP0 - z_IP, eps)

            cuts = ip.get_all_gmi_cuts()
            if not cuts:
                continue

            if cuts_per_instance is not None and cuts_per_instance > 0 and len(cuts) > cuts_per_instance:
                idxs = np.array(rng.choice(len(cuts), size=cuts_per_instance, replace=False)).tolist()
                cuts = [cuts[i] for i in idxs]

            cut_iter = cuts
            if use_tqdm and len(cuts) > 50:
                cut_iter = tqdm(cuts, desc=f"Cuts {label} inst{idx}", unit="cut", leave=False)

            for cut in cut_iter:
                x_vec = [float(cut['efficacy']), float(cut['parallelism'])]

                try:
                    ip2 = IP(A, b, c, L=[0]*A.shape[1], U=[np.inf]*A.shape[1])
                    ip2.cuts = [{'alpha': cut['alpha'], 'beta': cut['beta']}]
                    z_LP_cut = ip2.get_tableau()['optimal_value']
                except Exception as e:
                    print(f"[warn] LP with cut failed ({label}, inst {idx}): {e}. Skipping this cut.")
                    continue

                improve = max(0.0, z_LP0 - z_LP_cut)
                y_val = min(1.0, improve / gap)

                X_all.append(x_vec)
                y_all.append(y_val)

    if not X_all:
        print('[err] No training samples were generated. Nothing to write.')
        return

    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.float32)

    if out_path:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            ensure_dir(out_dir)
        final_out = out_path
    else:
        if not out_label:
            out_label = 'mix_dataset'
        out_dir = os.path.join('data', 'train_MLP', out_label)
        ensure_dir(out_dir)
        final_out = os.path.join(out_dir, 'training_data.npz')

    np.savez(final_out, X=X, y=y)
    print(f"[ok] Saved aggregated training data: X {X.shape}, y {y.shape} -> {final_out}")

def main():
    parser = argparse.ArgumentParser(description='Generate/restructure datasets for multiple distributions.')
    parser.add_argument('--dists', type=str, default='10x20,15x30',
                        help='Comma-separated distributions, e.g., "10x20,15x30"')
    parser.add_argument('--data_root', type=str, default='data', help='Root data folder')
    parser.add_argument('--num_train', type=int, default=100, help='Number of training instances per distribution')
    parser.add_argument('--num_test', type=int, default=100, help='Number of testing instances per distribution')
    parser.add_argument('--seed', type=int, default=0, help='Base random seed')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing .npz files if present')
    parser.add_argument('--copy_legacy', action='store_true', help='Copy existing data/train,test into labeled folder if shapes match')
    parser.add_argument('--no_tqdm', action='store_true', help='Disable tqdm progress bars')
    parser.add_argument('--build_mlp_data', action='store_true', help='Also build training_data.npz for MLP from all selected distributions (Scheme A: LP gap closed).')
    parser.add_argument('--mlp_max_instances_per_dist', type=int, default=50, help='Max training instances to use per distribution for labeling (use <= available).')
    parser.add_argument('--mlp_cuts_per_instance', type=int, default=-1, help='Cuts per instance for labeling; -1 means use all available cuts.')
    parser.add_argument('--mlp_out_label', type=str, default='mix_m10n20_m15n30', help='(Deprecated if --mlp_out_path provided) Output subfolder label under data/train_MLP for the aggregated training set.')
    parser.add_argument('--mlp_out_path', type=str, default='data/training_data.npz', help='Direct output path for aggregated training data (e.g., data/training_data.npz). Overrides --mlp_out_label.')
    parser.add_argument('--mlp_eps', type=float, default=1e-9, help='Epsilon to avoid divide-by-zero in gap normalization.')
    args = parser.parse_args()

    dists = parse_dists(args.dists)
    if not dists:
        print('[err] No valid distributions parsed from --dists')
        return

    use_tqdm = not args.no_tqdm

    for m, n, label in dists:
        if args.copy_legacy:
            try_copy_existing_default(args.data_root, label)

        seed = int(args.seed + 100000 * m + 1000 * n)
        generate_split_for_dist(m, n, args.data_root, args.num_train, args.num_test, seed, args.overwrite, use_tqdm)

    if args.build_mlp_data:
        build_mlp_training_data_across_dists(
            dists=dists,
            data_root=args.data_root,
            out_label=args.mlp_out_label,
            out_path=args.mlp_out_path,
            max_instances_per_dist=args.mlp_max_instances_per_dist,
            cuts_per_instance=args.mlp_cuts_per_instance,
            eps=args.mlp_eps,
            use_tqdm=use_tqdm,
        )


if __name__ == '__main__':
    main()
