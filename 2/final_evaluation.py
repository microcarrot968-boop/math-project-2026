# Final evaluation of the selected Naive Bayes model
from pathlib import Path
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from parameter_tuning import select_features, log_odds, evaluate, setup_logging

ROOT = Path(__file__).resolve().parent
METRICS = ['Accuracy', 'Precision', 'Recall', 'Balanced Accuracy']


def main():
    # Show the training logs of the final model (single training on all 2021 data)
    setup_logging('INFO', show_training_details=True)

    # Step 1. Select the best configuration using training CV results only
    best = pd.read_csv(ROOT / 'tuning_results' / 'best_parameters.csv')
    best = best.sort_values(['Balanced Accuracy', 'Precision'], ascending=False).iloc[0]
    distribution = best['Distribution']
    feature_set = int(best['Feature Set'])
    value = float(best['Scale or Margin'])
    threshold = float(best['Threshold'])
    prefix = 'bayes_s' if distribution == 'Gaussian' else 'bayes_uniform_s'
    model = importlib.import_module(prefix + str(feature_set))
    output = ROOT / 'final_results'
    output.mkdir(exist_ok=True)

    print('Selected configuration (2021 cross-validation):')
    print(best.to_string())

    # Step 2. Retrain the selected model using all 2021 data
    train_rows, train_labels = model.load_raw_data(str(ROOT / 'training.csv'))
    parameters = model.training(train_rows, train_labels)

    # Step 3. Load 2022 data and predict using default and tuned settings
    test_rows, test_labels = model.load_raw_data(str(ROOT / 'testing.csv'))
    y = np.asarray(test_labels)
    X = select_features(test_rows, feature_set)
    default_value = 1.0 if distribution == 'Gaussian' else 0.0
    configurations = [('Default', default_value, 0.5), ('Tuned', value, threshold)]
    results = []
    predictions = {}
    for name, setting, cutoff in configurations:
        odds = log_odds(X, parameters, distribution, setting)
        pred = (odds > np.log(cutoff / (1 - cutoff))).astype(int)
        predictions[name] = pred
        scores = np.asarray(evaluate(y, pred)) * 100
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        results.append([name, distribution, feature_set, setting, cutoff,
                        *scores, tn, fp, fn, tp])
    # Step 4. Save evaluation scores and individual predictions
    columns = ['Model', 'Distribution', 'Feature Set', 'Scale or Margin', 'Threshold',
               *METRICS, 'TN', 'FP', 'FN', 'TP']
    df = pd.DataFrame(results, columns=columns)
    df.to_csv(output / 'final_results.csv', index=False)
    pd.DataFrame({'Date': [row[0] for row in test_rows], 'Actual': y,
                  'Default Prediction': predictions['Default'],
                  'Tuned Prediction': predictions['Tuned']}).to_csv(
                      output / 'predictions.csv', index=False)
    print('\n2022 test results (scores in %):')
    print(df.round(2).to_string(index=False))
    print('\nChange after tuning (percentage points):')
    print((df.loc[1, METRICS] - df.loc[0, METRICS]).astype(float).round(2).to_string())

    # Step 5. Save performance comparison graph
    ax = df.set_index('Model')[METRICS].T.plot(kind='bar', figsize=(10, 6), rot=0)
    ax.set(title=f'{distribution} S{feature_set}: Default vs Tuned (2022 Test)',
           ylabel='Score (%)', ylim=(0, 110))
    ax.grid(axis='y', alpha=0.3)
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.1f', fontsize=9)
    ax.figure.tight_layout()
    ax.figure.savefig(output / '01_final_comparison.png', dpi=300)
    plt.close(ax.figure)

    # Step 6. Save confusion matrices with the same color scale
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    matrices = [confusion_matrix(y, predictions[name], labels=[0, 1])
                for name, _, _ in configurations]
    vmax = max(matrix.max() for matrix in matrices)
    for ax, matrix, (name, _, _) in zip(axes, matrices, configurations):
        ConfusionMatrixDisplay(matrix, display_labels=['Normal', 'Abnormal']).plot(
            ax=ax, cmap='Blues', colorbar=False, values_format='d',
            im_kw={'vmin': 0, 'vmax': vmax})
        ax.set_title(name)
    fig.suptitle(f'{distribution} S{feature_set}: Confusion Matrices (2022 Test)')
    fig.tight_layout()
    fig.savefig(output / '02_confusion_matrices.png', dpi=300)
    plt.close(fig)
    print('\nResults saved to:', output)


if __name__ == '__main__':
    main()