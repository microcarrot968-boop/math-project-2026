# EM convergence and number-of-components (k) tuning for bayes_gmm_s3.py
from pathlib import Path
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, balanced_accuracy_score

import bayes_gmm_s3 as gmm

ROOT = Path(__file__).resolve().parent
K_VALUES = [1, 2, 3, 4, 5]
logger = logging.getLogger('gmm_tuning')


def evaluate(y, predictions):
    return [accuracy_score(y, predictions) * 100,
            precision_score(y, predictions, zero_division=0) * 100,
            recall_score(y, predictions, zero_division=0) * 100,
            balanced_accuracy_score(y, predictions) * 100]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--show-training-details', action='store_true',
                        help='Print the EM logs of every fold')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(name)s: %(message)s', datefmt='%H:%M:%S')
    logging.getLogger('bayes_gmm_s3').setLevel(
        logging.INFO if args.show_training_details else logging.WARNING)

    output = ROOT / 'gmm_results'
    output.mkdir(exist_ok=True)

    # Step 1. Load data
    train_rows, train_labels = gmm.load_raw_data(str(ROOT / 'training.csv'))
    test_rows, test_labels = gmm.load_raw_data(str(ROOT / 'testing.csv'))
    rows, y = np.asarray(train_rows, dtype=object), np.asarray(train_labels)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(rows, y))

    # Step 2. 5-fold CV on 2021 for each k (k = 1 is the plain Gaussian NB)
    results = []
    for k in K_VALUES:
        gmm.N_COMPONENTS = k
        fold_scores = []
        for i, (tr, va) in enumerate(folds, 1):
            params = gmm.training(rows[tr].tolist(), y[tr].tolist())
            pred = [gmm.predict(r, params) for r in rows[va].tolist()]
            fold_scores.append(evaluate(y[va], pred))
            logger.info('[CV] k=%d fold %d/5: balanced accuracy %.2f%%', k, i, fold_scores[-1][3])
        cv = np.mean(fold_scores, axis=0)

        # 2022 test score, reported for reference only (not used for selection)
        params = gmm.training(train_rows, train_labels)
        test = evaluate(test_labels, [gmm.predict(r, params) for r in test_rows])
        results.append([k, *cv, *test])
        logger.info('[CV] k=%d: CV balanced accuracy %.2f%% | test acc %.1f, prec %.1f, rec %.1f',
                    k, cv[3], test[0], test[1], test[2])

    columns = ['k', 'CV Accuracy', 'CV Precision', 'CV Recall', 'CV Balanced Accuracy',
               'Test Accuracy', 'Test Precision', 'Test Recall', 'Test Balanced Accuracy']
    df = pd.DataFrame(results, columns=columns)
    df.to_csv(output / 'gmm_k_results.csv', index=False)
    best = df.sort_values(['CV Balanced Accuracy', 'CV Precision'], ascending=False).iloc[0]
    print('\nResults by k (scores in %):')
    print(df.round(2).to_string(index=False))
    print('\nBest k by 2021 CV balanced accuracy:', int(best['k']))

    # Step 3. Graph: performance vs k
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, prefix in zip(axes, ['CV', 'Test']):
        for metric in ['Accuracy', 'Precision', 'Recall', 'Balanced Accuracy']:
            ax.plot(df['k'], df[f'{prefix} {metric}'], marker='o', label=metric)
        ax.axvline(best['k'], color='gray', lw=0.8)
        ax.set(title='2021 5-fold CV (used for selection)' if prefix == 'CV' else '2022 test (reference)',
               xlabel='number of components k', xticks=K_VALUES, ylim=(0, 105))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Score (%)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Gaussian Mixture NB (S3): number of components (gray = best k)')
    fig.tight_layout()
    fig.savefig(output / '01_k_tuning.png', dpi=300)
    plt.close(fig)

    # Step 4. Graph: EM convergence (all 2021 data, best k)
    k = int(best['k'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, c in zip(axes, [0, 1]):
        X_c = [gmm.select_features(r) for r, label in zip(train_rows, train_labels) if label == c]
        for j, name in enumerate(gmm.FEATURE_NAMES):
            curve = gmm.fit_gmm_1d([x[j] for x in X_c], k, 'curve')['history']
            gain = [v - curve[0] for v in curve]
            ax.plot(range(1, len(gain) + 1), gain, marker='.', markersize=3,
                    label=f'{name} ({len(curve)} iter)')
        ax.set(title=f'class {c} ({gmm.CLASS_NAMES[c]}), k={k}', xlabel='EM iteration',
               ylabel='log-likelihood gain over iteration 1')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('EM convergence: log-likelihood increases every iteration')
    fig.tight_layout()
    fig.savefig(output / '02_em_convergence.png', dpi=300)
    plt.close(fig)

    # Step 5. Graph: learned mixture vs single Gaussian (abnormal class, power)
    gmm.N_COMPONENTS = k
    values = [r[7] for r, label in zip(train_rows, train_labels) if label == 1]
    mix = gmm.fit_gmm_1d(values, k, 'plot')
    gmm.N_COMPONENTS = 1
    single = gmm.fit_gmm_1d(values, 1, 'plot')
    xs = np.linspace(min(values) - 50, max(values) + 50, 400)
    density = lambda g: [sum(w * np.exp(gmm.log_gaussian(x, m, v))
                             for w, m, v in zip(g['weights'], g['means'], g['variances'])) for x in xs]
    plt.figure(figsize=(7, 4.5))
    plt.hist(values, bins=15, density=True, alpha=0.4, color='tomato', label='abnormal days (2021)')
    plt.plot(xs, density(single), 'k--', label='single Gaussian (k=1)')
    plt.plot(xs, density(mix), 'b-', label=f'Gaussian mixture (k={k}, EM)')
    plt.xlabel('power')
    plt.ylabel('density')
    plt.title('Abnormal class: power distribution')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / '03_power_mixture.png', dpi=300)
    plt.close()
    print('Results saved to:', output)


if __name__ == '__main__':
    main()
