"""Reconstruct the committed 300-row rent dataset from its 10 real ads.

Reconstructed from the 100- and 300-row dataset revisions, not recovered
original source code. Verified against the current dataset.csv.
Run without arguments to verify; use --output PATH to write a new CSV.
"""

import argparse
import csv
import random
from pathlib import Path
from statistics import linear_regression

DATA_DIR = Path(__file__).resolve().parent
FIELDS = ['area_m2', 'monthly_rent_dkk', 'source_url', 'data_type', 'split']
URL_PREFIX = 'https://www.boligportal.dk/lejligheder/k%C3%B8benhavn/'

# Original BoligPortal observations, in the committed order (23 Nov 2026).
# The two real test observations are never used to fit the generation model.
REAL_ADS = [
    (26, 7650, '26m2-1-vaer-id-5692349', 'train'),
    (156, 26012, '156m2-5-vaer-id-5692489', 'train'),
    (70, 14995, '70m2-3-vaer-id-5680006', 'train'),
    (34, 9700, '34m2-1-vaer-id-5692487', 'train'),
    (89, 19995, '89m2-3-vaer-id-5692241', 'train'),
    (85, 14500, '85m2-3-vaer-id-5692279', 'test'),
    (39, 9100, '39m2-1-vaer-id-5421069', 'train'),
    (117, 20486, '117m2-4-vaer-id-5177647', 'test'),
    (95, 16000, '95m2-3-vaer-id-5692486', 'train'),
    (57, 13995, '57m2-2-vaer-id-5680007', 'train'),
]

# Historical row layout from the 300-row Git revision (zero-based positions).
# These positions preserve the published order; they do not contain generated rents.
REAL_POSITIONS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
ORIGINAL_TEST_POSITIONS = {
    5, 7, 9, 17, 24, 25, 33, 42, 45, 46, 57, 60, 63, 73, 75, 76,
    77, 78, 90, 92, 93, 97, 104, 109, 111, 113, 119, 144, 148, 152,
    157, 164, 165, 175, 180, 182, 192, 196, 203, 211, 215, 218, 221,
    226, 229, 231, 233, 234, 237, 238, 239, 249, 250, 266, 278, 281,
    286, 289, 295, 297,
}
# Four synthetic test rows retained in the final six-case experiment.
FINAL_TEST_POSITIONS = {5, 7, 119, 144, 211, 297}


def generate_batch(count, seed, slope, intercept, residuals, seen, low, high,
                   excluded_areas, *, use_filtered_sizes):
    """Draw an area and a training residual; reject duplicate synthetic pairs."""
    rng = random.Random(seed)
    sizes = [area for area in range(low, high + 1) if area not in excluded_areas]
    result = []
    while len(result) < count:
        area = rng.choice(sizes) if use_filtered_sizes else rng.randint(low, high)
        residual = rng.choice(residuals)
        rent = round((intercept + slope * area + residual) / 50) * 50
        if area in excluded_areas or (area, rent) in seen:
            continue
        seen.add((area, rent))
        result.append((area, rent))
    return result


def generate_rows():
    """Generate synthetic observations using only the 8 real training rents."""
    train = [(area, rent) for area, rent, _, split in REAL_ADS if split == 'train']
    x, y = zip(*train)
    slope, intercept = linear_regression(x, y)
    residuals = [rent - (intercept + slope * area) for area, rent in train]
    excluded_areas = {area for area, _, _, split in REAL_ADS if split == 'test'}
    low, high = min(x), max(x)
    seen = set()

    # First expansion: 10 -> 100 rows (72 synthetic train, 18 synthetic test).
    first = generate_batch(90, 42, slope, intercept, residuals, seen, low, high,
                           excluded_areas, use_filtered_sizes=False)
    # Second expansion: 100 -> 300 (160 synthetic train, 40 synthetic test).
    extra = generate_batch(200, 300, slope, intercept, residuals, seen, low, high,
                           excluded_areas, use_filtered_sizes=True)
    synthetic_train = iter(first[:72] + extra[:160])
    synthetic_test = iter(first[72:] + extra[160:])

    # Reconstruct the historical layout, then apply the final six-case split.
    real_by_position = dict(zip(REAL_POSITIONS, REAL_ADS))
    rows = []
    for position in range(300):
        if position in real_by_position:
            area, rent, slug, split = real_by_position[position]
            source_url, data_type = URL_PREFIX + slug, 'real'
        else:
            group = synthetic_test if position in ORIGINAL_TEST_POSITIONS else synthetic_train
            area, rent = next(group)
            source_url, data_type = '', 'synthetic'
            split = 'test' if position in FINAL_TEST_POSITIONS else 'train'
        rows.append(dict(zip(FIELDS, map(str, (area, rent, source_url, data_type, split)))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', type=Path, default=DATA_DIR / 'dataset.csv',
                        help='Existing CSV to verify (default: dataset.csv)')
    parser.add_argument('--output', type=Path, help='Write reconstructed data to a new CSV')
    args = parser.parse_args()
    rows = generate_rows()
    if args.output is not None:
        # Exclusive creation prevents accidental replacement of the experiment dataset.
        with args.output.open('x', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f'Generated {len(rows)} rows: {args.output}')
    else:
        with args.check.open(encoding='utf-8', newline='') as file:
            expected = list(csv.DictReader(file))
        if rows != expected:
            raise SystemExit('Verification failed: reconstructed rows differ from dataset.')
        print('Verified: all 300 rows match the existing dataset, in the same order.')
        print('10 real + 290 synthetic; 294 train + 6 test.')
        print('Generation fit and residuals use only the 8 real training ads.')


if __name__ == '__main__':
    main()
