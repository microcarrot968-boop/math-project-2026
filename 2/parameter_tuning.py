# Parameter tuning for Gaussian and Uniform Naive Bayes
from pathlib import Path
import argparse
import importlib
import logging
import time
from itertools import product
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, balanced_accuracy_score

# Step 1. Set experiment conditions
ROOT = Path(__file__).resolve().parent
THRESHOLDS = np.arange(1, 10) / 10
SCALES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
MARGINS = [0, 0.05, 0.10, 0.15, 0.20, 0.30]

logger = logging.getLogger('parameter_tuning')
MODEL_MODULES = ['bayes_s1', 'bayes_s2', 'bayes_s3',
                 'bayes_uniform_s1', 'bayes_uniform_s2', 'bayes_uniform_s3']


def setup_logging(level='INFO', show_training_details=False):
    """Fold-level logs from this script; per-class parameter logs of every
    fold (30 trainings) only when show_training_details is set."""
    logging.basicConfig(level=level,
                        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
                        datefmt='%H:%M:%S')
    for name in MODEL_MODULES:
        logging.getLogger(name).setLevel(level if show_training_details else logging.WARNING)


def select_features(rows, feature_set):
    X = []
    for row in rows:
        features = [row[7]]
        if feature_set >= 2:
            features.append(row[1])
        if feature_set == 3:
            features.append(row[2] - row[3])
        X.append(features)
    return np.array(X, dtype=float)


# Step 2. Calculate the log posterior odds using existing training functions
def log_odds(X, parameters, distribution, value):
    scores = []
    for c in [0, 1]:
        prior, first, second = parameters[c]
        first = np.asarray(first)
        second = np.asarray(second)
        if distribution == 'Gaussian':
            variance = second * value**2
            log_density = -0.5 * np.log(2 * np.pi * variance)
            log_density = log_density - (X - first)**2 / (2 * variance)
        else:
            span = second - first
            lower = first - value * span
            upper = second + value * span
            width = np.maximum(upper - lower, 1e-12)
            density = np.where((X >= lower) & (X <= upper), 1 / width, 1e-12)
            log_density = np.log(density)
        scores.append(np.log(prior) + np.sum(log_density, axis=1))
    return scores[1] - scores[0]

def evaluate(y, predictions):
    return [accuracy_score(y, predictions),
            precision_score(y, predictions, zero_division=0),
            recall_score(y, predictions, zero_division=0),
            balanced_accuracy_score(y, predictions)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-l', '--log', default='INFO',
                        help='Log level (DEBUG/INFO/WARNING/ERROR/CRITICAL)')
    parser.add_argument('--show-training-details', action='store_true',
                        help='Also print the learned parameters of every fold')
    args = parser.parse_args()
    setup_logging(args.log, args.show_training_details)

    # Step 3. Load only the 2021 training data
    output = ROOT / 'tuning_results'
    output.mkdir(exist_ok=True)
    
    loader = importlib.import_module('bayes_s1')
    rows, labels = loader.load_raw_data(str(ROOT / 'training.csv'))
    rows = np.asarray(rows, dtype=object)
    y = np.asarray(labels)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(rows, y))
    logger.info('[Data] training.csv: %d instances (normal %d, abnormal %d), %d-fold stratified CV',
                len(y), int((y == 0).sum()), int((y == 1).sum()), len(folds))
    results = []

    # Step 4. Compare all feature sets, distributions and parameter pairs
    for distribution, feature_set in product(['Gaussian', 'Uniform'], [1, 2, 3]):
        prefix = 'bayes_s' if distribution == 'Gaussian' else 'bayes_uniform_s'
        model = importlib.import_module(prefix + str(feature_set))
        values = SCALES if distribution == 'Gaussian' else MARGINS
        tag = f'[Training] {distribution} S{feature_set}'
        logger.info('%s: training on %d folds (features %s)', tag, len(folds), model.FEATURE_NAMES)
        fold_data = []
        for k, (train, val) in enumerate(folds, 1):
            start = time.time()
            parameters = model.training(rows[train].tolist(), y[train].tolist())
            X_val = select_features(rows[val], feature_set)
            fold_data.append((parameters, X_val, y[val]))
            logger.info('%s fold %d/%d: train=%d (abnormal %d), val=%d (abnormal %d), '
                        'prior P(abnormal)=%.4f, %.2f ms',
                        tag, k, len(folds), len(train), int(y[train].sum()),
                        len(val), int(y[val].sum()), parameters[1][0],
                        (time.time() - start) * 1000)
        for value in values:
            odds = [log_odds(X, params, distribution, value)
                    for params, X, _ in fold_data]
            for threshold in THRESHOLDS:
                cutoff = np.log(threshold / (1 - threshold))
                metrics = [evaluate(y_val, (score > cutoff).astype(int))
                           for score, (_, _, y_val) in zip(odds, fold_data)]
                accuracy, precision, recall, balanced = np.mean(metrics, axis=0) * 100
                results.append([distribution, feature_set, value, threshold,
                                accuracy, precision, recall, balanced])
        model_rows = [r for r in results if r[0] == distribution and r[1] == feature_set]
        top = max(model_rows, key=lambda r: (r[7], r[5]))
        logger.info('%s: tried %d settings, best CV balanced accuracy %.2f%% '
                    '(%s=%g, threshold=%g, precision %.2f%%, recall %.2f%%)',
                    tag, len(model_rows), top[7],
                    'scale' if distribution == 'Gaussian' else 'margin',
                    top[2], top[3], top[5], top[6])
        print(f'Completed {distribution} S{feature_set}')

    columns = ['Distribution', 'Feature Set', 'Scale or Margin', 'Threshold',
               'Accuracy', 'Precision', 'Recall', 'Balanced Accuracy']
    df = pd.DataFrame(results, columns=columns)
    df.to_csv(output / 'tuning_results.csv', index=False)

    # Step 5. Select the best parameters for each of the six models
    ranked = df.sort_values(['Balanced Accuracy', 'Precision'], ascending=False)
    best = ranked.drop_duplicates(['Distribution', 'Feature Set'])
    best.to_csv(output / 'best_parameters.csv', index=False)
    print('\nBest parameters for each model (5-fold CV, scores in %):')
    print(best.round(2).to_string(index=False))
    print('\nBest overall configuration:')
    print(best.iloc[0].to_string())

    # Step 6. Threshold tuning at the original distribution settings
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for i, distribution in enumerate(['Gaussian', 'Uniform']):
        default = 1.0 if distribution == 'Gaussian' else 0.0
        for j in range(3):
            ax = axes[i, j]
            subset = df[(df['Distribution'] == distribution) &
                        (df['Feature Set'] == j + 1) &
                        (df['Scale or Margin'] == default)]
            for metric in ['Accuracy', 'Precision', 'Recall', 'Balanced Accuracy']:
                ax.plot(subset['Threshold'], subset[metric], marker='o', label=metric)
            ax.set(title=f'{distribution} S{j+1}', xlabel='Threshold', ylim=(0, 105))
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel('Score (%)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Threshold Tuning (Default Scale / Margin, 5-fold CV)')
    fig.tight_layout()
    fig.savefig(output / '01_threshold_tuning.png', dpi=300)
    plt.close(fig)

    # Step 7. Distribution parameter tuning at threshold = 0.5
    for distribution, filename, xlabel in [
        ('Gaussian', '02_gaussian_scale.png', 'Standard Deviation Scale'),
        ('Uniform', '03_uniform_margin.png', 'Range Margin')]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for s in [1, 2, 3]:
            subset = df[(df['Distribution'] == distribution) &
                        (df['Feature Set'] == s) & (df['Threshold'] == 0.5)]
            ax.plot(subset['Scale or Margin'], subset['Balanced Accuracy'],
                    marker='o', label=f'S{s}')
        ax.set(title=f'{distribution} Parameter Tuning (Threshold = 0.5)',
               xlabel=xlabel, ylabel='Balanced Accuracy (%)', ylim=(0, 105))
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=300)
        plt.close(fig)

    # Step 8. Save a joint parameter heatmap for the best model of each distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, distribution in zip(axes, ['Gaussian', 'Uniform']):
        s = int(best[best['Distribution'] == distribution].iloc[0]['Feature Set'])
        subset = df[(df['Distribution'] == distribution) & (df['Feature Set'] == s)]
        table = subset.pivot(index='Scale or Margin', columns='Threshold', values='Balanced Accuracy')
        im = ax.imshow(table.values, aspect='auto', origin='lower', vmin=0, vmax=100)
        ax.set_xticks(range(len(table.columns)), [f'{v:g}' for v in table.columns])
        ax.set_yticks(range(len(table.index)), [f'{v:g}' for v in table.index])
        ax.set(title=f'{distribution} S{s}', xlabel='Threshold',
               ylabel='Scale' if distribution == 'Gaussian' else 'Margin')
        fig.colorbar(im, ax=ax, label='Balanced Accuracy (%)')
    fig.suptitle('Joint Parameter Tuning (5-fold CV)')
    fig.tight_layout()
    fig.savefig(output / '04_joint_tuning.png', dpi=300)
    plt.close(fig)
    print('\nResults saved to:', output)


if __name__ == '__main__':
    main()
