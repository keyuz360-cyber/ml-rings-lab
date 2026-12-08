"""Run the concentric-ring classification experiment using Python's standard library."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean, stdev


NEIGHBORS = (1, 3, 7, 15)
NOISE_LEVELS = (0.12, 0.23)
SEEDS = tuple(range(40, 50))
DISPLAY_SEED = 42
EPOCHS = 30
GRID_SIZE = 57
LIMIT = 2.0


def make_split(seed, noise):
    """Draw new angles and radial offsets for training and test sets."""
    rng = random.Random(seed)
    splits = []
    for count in (40, 20):
        samples = []
        for label, radius in enumerate((0.55, 1.15)):
            for _ in range(count):
                angle = rng.uniform(0, math.tau)
                r = radius + rng.gauss(0, noise)
                samples.append((r * math.cos(angle), r * math.sin(angle), label))
        splits.append(samples)
    return splits


def knn_predictions(train, x, y):
    ordered = sorted(train, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
    return {k: int(sum(p[2] for p in ordered[:k]) > k / 2) for k in NEIGHBORS}


def features(x, y, radial):
    return (x * x + y * y,) if radial else (x, y)


def fit_perceptron(train, seed, radial=False):
    weights = [0.0] * (1 if radial else 2)
    bias = 0.0
    rng = random.Random(seed)
    order = list(range(len(train)))
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for index in order:
            x, y, label = train[index]
            vector = features(x, y, radial)
            score = sum(w * v for w, v in zip(weights, vector)) + bias
            delta = label - int(score >= 0)
            weights = [w + delta * v for w, v in zip(weights, vector)]
            bias += delta

    def predict(x, y):
        vector = features(x, y, radial)
        return int(sum(w * v for w, v in zip(weights, vector)) + bias >= 0)

    return predict


def evaluate(seed, noise):
    train, test = make_split(seed, noise)
    linear = fit_perceptron(train, seed)
    radial = fit_perceptron(train, seed, radial=True)

    def predict(x, y):
        result = {f'knn{k}': label for k, label in knn_predictions(train, x, y).items()}
        result.update(linear=linear(x, y), radial=radial(x, y))
        return result

    test_predictions = [predict(x, y) for x, y, _ in test]
    correct = Counter({name: 0 for name in test_predictions[0]})
    for (_, _, label), predictions in zip(test, test_predictions):
        for name, prediction in predictions.items():
            correct[name] += int(prediction == label)

    example = None
    if seed == DISPLAY_SEED:
        step = 2 * LIMIT / GRID_SIZE
        grid = {name: [] for name in correct}
        for row in range(GRID_SIZE):
            y = LIMIT - (row + 0.5) * step
            for column in range(GRID_SIZE):
                x = -LIMIT + (column + 0.5) * step
                for name, label in predict(x, y).items():
                    grid[name].append(str(label))
        example = {
            'train': train,
            'test': test,
            'predictions': test_predictions,
            'correct': dict(correct),
            'grid': {name: ''.join(values) for name, values in grid.items()},
        }
    return {name: count / len(test) for name, count in correct.items()}, example


def run_experiment():
    conditions = []
    for noise in NOISE_LEVELS:
        per_seed = []
        for seed in SEEDS:
            accuracy, example = evaluate(seed, noise)
            per_seed.append(accuracy)
            if example is not None:
                display = example
        summary = {}
        for name in per_seed[0]:
            scores = [trial[name] for trial in per_seed]
            average = mean(scores)
            deviation = stdev(scores)
            summary[name] = {'mean': average, 'sd': deviation,
                             'display': f'{average:.2%} ± {100 * deviation:.1f} pp'}
        conditions.append({'noise': noise, 'summary': summary, 'per_seed': per_seed, 'display': display})
    return {'conditions': conditions, 'seeds': SEEDS, 'display_seed': DISPLAY_SEED,
            'limit': LIMIT, 'grid_size': GRID_SIZE, 'neighbors': NEIGHBORS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'), help='output directory')
    args = parser.parse_args()
    data = run_experiment()
    args.out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    html = template.replace('/* EXPERIMENT_DATA */', json.dumps(data, separators=(',', ':')))
    (args.out / 'index.html').write_text(html, encoding='utf-8')
    (args.out / 'metrics.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    for condition in data['conditions']:
        print(f"σ = {condition['noise']:.2f}   10 seeds, mean ± sample SD")
        for name, stats in condition['summary'].items():
            correct = condition['display']['correct'][name]
            print(f"  {name:6} {stats['display']:18}  |  seed 42: {correct}/40")
    print(f"HTML: {args.out / 'index.html'}")


if __name__ == '__main__':
    main()
