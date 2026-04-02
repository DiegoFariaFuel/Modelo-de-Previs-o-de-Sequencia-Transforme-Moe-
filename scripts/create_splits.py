#!/usr/bin/env python3
"""
Cria splits stratificados (train/val/test) a partir de `sequencias_bronca.csv`.
Uso:
  python scripts/create_splits.py --input sequencias_bronca.csv --out-dir data_splits --seed 42 --train 0.8 --val 0.1 --test 0.1
"""
import argparse
import csv
import os
import random
from collections import defaultdict

parser = argparse.ArgumentParser(description='Create stratified train/val/test splits from sequences CSV')
parser.add_argument('--input', required=True, help='Input CSV file (each row: 5 inputs, target)')
parser.add_argument('--out-dir', default='data_splits', help='Directory to write splits')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--train', type=float, default=0.8)
parser.add_argument('--val', type=float, default=0.1)
parser.add_argument('--test', type=float, default=0.1)
parser.add_argument('--min-val-per-class', type=int, default=5, help='Ensure at least this many examples per class in validation when possible')
args = parser.parse_args()

random.seed(args.seed)
assert abs(args.train + args.val + args.test - 1.0) < 1e-6, 'train+val+test must sum to 1.0'

os.makedirs(args.out_dir, exist_ok=True)

# Read sequences
rows = []
with open(args.input, 'r', newline='', encoding='utf-8') as f:
    reader = csv.reader(f)
    for r in reader:
        if len(r) < 6:
            continue
        inputs = [int(x) for x in r[:5]]
        target = int(r[5])
        rows.append((inputs, target))

# Group by target for stratified assignment
by_class = defaultdict(list)
for i, (x, y) in enumerate(rows):
    by_class[y].append(i)

train_idx = []
val_idx = []
test_idx = []

for cls, idxs in by_class.items():
    random.shuffle(idxs)
    n = len(idxs)
    n_val = max(int(round(args.val * n)), min(args.min_val_per_class, n)) if n > 0 else 0
    n_test = int(round(args.test * n))
    n_train = n - n_val - n_test
    # adjust if rounding issues
    if n_train < 0:
        n_train = max(0, n - n_val)
        n_test = n - n_val - n_train
    train_idx.extend(idxs[:n_train])
    val_idx.extend(idxs[n_train:n_train + n_val])
    test_idx.extend(idxs[n_train + n_val:n_train + n_val + n_test])

# If some examples unassigned due to rounding, assign to train
assigned = set(train_idx) | set(val_idx) | set(test_idx)
for i in range(len(rows)):
    if i not in assigned:
        train_idx.append(i)

# Write out files
def write_split(idxs, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        for i in idxs:
            inputs, target = rows[i]
            writer.writerow(inputs + [target])

write_split(train_idx, os.path.join(args.out_dir, 'train.csv'))
write_split(val_idx, os.path.join(args.out_dir, 'val.csv'))
write_split(test_idx, os.path.join(args.out_dir, 'test.csv'))

# Summary
print(f"Total examples: {len(rows)}")
print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

# Class distribution
from collections import Counter
print('\nClass distribution (train):')
print(Counter(rows[i][1] for i in train_idx))
print('\nClass distribution (val):')
print(Counter(rows[i][1] for i in val_idx))
print('\nClass distribution (test):')
print(Counter(rows[i][1] for i in test_idx))
