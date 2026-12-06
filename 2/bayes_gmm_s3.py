import os
import sys
import math
import argparse
import logging
import time

logger = logging.getLogger(__name__)

FEATURE_NAMES = ['power', 'avg (temperature)', 'temperature range']
CLASS_NAMES = {0: "normal", 1: "abnormal"}

# EM hyperparameters (overridden by command-line options)
N_COMPONENTS = 2       # number of Gaussian components per class and feature (k)
MAX_ITER = 300         # maximum number of EM iterations
TOL = 1e-6             # stop when the average log-likelihood improves less than this
MIN_VARIANCE = 1e-3    # variance floor (relative to the feature variance) to avoid collapse


def select_features(row):
    # Power + Average Temperature + Temperature Range (same as S3)
    return [row[7], row[1], row[2] - row[3]]


def log_gaussian(x, mean, variance):
    return -0.5 * math.log(2 * math.pi * variance) - (x - mean) ** 2 / (2 * variance)


def log_sum_exp(values):
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def fit_gmm_1d(values, k, tag):
    """Fit a 1-D Gaussian mixture with k components to real data using EM.

    E-step: responsibility r[i][j] = P(component j | x_i)
    M-step: re-estimate weight, mean and variance of each component
            from the real data, weighted by the responsibilities.
    """
    n = len(values)
    total_mean = sum(values) / n
    total_var = max(sum((v - total_mean) ** 2 for v in values) / n, 1e-12)
    floor = MIN_VARIANCE * total_var

    # Initialization (deterministic): means at evenly spaced quantiles
    ordered = sorted(values)
    means = [ordered[int((j + 0.5) * n / k)] for j in range(k)]
    variances = [total_var] * k
    weights = [1.0 / k] * k

    history = []
    prev = None
    converged = False
    for it in range(1, MAX_ITER + 1):
        # E-step
        resp = []
        log_likelihood = 0.0
        for x in values:
            logs = [math.log(weights[j]) + log_gaussian(x, means[j], variances[j]) for j in range(k)]
            total = log_sum_exp(logs)
            log_likelihood += total
            resp.append([math.exp(l - total) for l in logs])
        avg_ll = log_likelihood / n
        history.append(avg_ll)

        # M-step
        for j in range(k):
            nj = sum(r[j] for r in resp) + 1e-12
            weights[j] = nj / n
            means[j] = sum(r[j] * x for r, x in zip(resp, values)) / nj
            var = sum(r[j] * (x - means[j]) ** 2 for r, x in zip(resp, values)) / nj
            variances[j] = max(var, floor)

        change = float('nan') if prev is None else avg_ll - prev
        logger.debug("[EM] %s iter %3d: avg log-likelihood = %.6f (change %+.2e)",
                     tag, it, avg_ll, change)
        if prev is not None and abs(avg_ll - prev) < TOL:
            converged = True
            break
        prev = avg_ll

    logger.info("[EM] %s %s after %d iterations, avg log-likelihood %.4f -> %.4f",
                tag, "converged" if converged else "stopped (max_iter)",
                it, history[0], avg_ll)
    return {'weights': weights, 'means': means, 'variances': variances,
            'iterations': it, 'converged': converged, 'history': history}


def training(instances, labels):
    # Step 1. Select features
    X = [select_features(row) for row in instances]

    start = time.time()
    logger.info("[Training] started: %d samples, %d feature(s) %s, model = Gaussian mixture (k=%d), EM",
                len(X), len(FEATURE_NAMES), FEATURE_NAMES, N_COMPONENTS)

    # Step 2. Prior + one Gaussian mixture per class and feature (learned by EM)
    parameters = {}
    for c in [0, 1]:
        X_c = [row for row, label in zip(X, labels) if label == c]
        if not X_c:
            raise ValueError("Both classes must exist in training data")

        prior = len(X_c) / len(X)
        logger.info("[Training] class %d (%s): %d samples, prior P(y=%d) = %.4f",
                    c, CLASS_NAMES[c], len(X_c), c, prior)

        mixtures = []
        for j, name in enumerate(FEATURE_NAMES):
            values = [row[j] for row in X_c]
            gmm = fit_gmm_1d(values, N_COMPONENTS, "class {} / {}".format(c, name))
            for w, m, v in zip(gmm['weights'], gmm['means'], gmm['variances']):
                logger.info("[Training]   %-18s weight = %.3f, mean = %9.3f, std = %8.3f",
                            name, w, m, v ** 0.5)
            mixtures.append(gmm)

        parameters[c] = (prior, mixtures)

    logger.info("[Training] finished in %.2f ms", (time.time() - start) * 1000)
    return parameters


def predict(instance, parameters):
    # Step 1. Select the same features as training
    x = select_features(instance)

    # Step 2. log P(y) + sum_i log P(x_i | y), with P(x_i | y) a Gaussian mixture
    scores = {}
    for c in [0, 1]:
        prior, mixtures = parameters[c]
        score = math.log(prior)
        for value, gmm in zip(x, mixtures):
            score += log_sum_exp([math.log(w) + log_gaussian(value, m, v)
                                  for w, m, v in zip(gmm['weights'], gmm['means'], gmm['variances'])])
        scores[c] = score

    # Step 3. Return the class with the higher score
    return 1 if scores[1] > scores[0] else 0

def report(predictions, answers):
    if len(predictions) != len(answers):
        logging.error("The lengths of two arguments should be same")
        sys.exit(1)

    # accuracy
    correct = 0
    for idx in range(len(predictions)):
        if predictions[idx] == answers[idx]:
            correct += 1
    accuracy = round(correct / len(answers), 2) * 100
    # precision
    tp = 0
    fp = 0
    for idx in range(len(predictions)):
        if predictions[idx] == 1:
            if answers[idx] == 1:
                tp += 1
            else:
                fp += 1
    precision = round(tp / (tp + fp), 2) * 100

    # recall
    tp = 0
    fn = 0
    for idx in range(len(answers)):
        if answers[idx] == 1:
            if predictions[idx] == 1:
                tp += 1
            else:
                fn += 1
    recall = round(tp / (tp + fn), 2) * 100
    logging.info("accuracy: {}%".format(accuracy))
    logging.info("precision: {}%".format(precision))
    logging.info("recall: {}%".format(recall))

def load_raw_data(fname):
    instances = []
    labels = []
    with open(fname, "r") as f:
        f.readline()
        for line in f:
            tmp = line.strip().split(", ")
            tmp[1] = float(tmp[1])
            tmp[2] = float(tmp[2])
            tmp[3] = float(tmp[3])
            tmp[4] = float(tmp[4])
            tmp[5] = int(tmp[5])
            tmp[6] = int(tmp[6])
            tmp[7] = float(tmp[7])
            tmp[8] = int(tmp[8])
            instances.append(tmp[:-1])
            labels.append(tmp[-1])
    return instances, labels
def run(train_file, test_file):
    # training phase
    instances, labels = load_raw_data(train_file)
    logging.debug("instances: {}".format(instances))
    logging.debug("labels: {}".format(labels))
    logger.info("[Data] training file %s: %d instances (normal %d, abnormal %d)",
                train_file, len(labels), labels.count(0), labels.count(1))
    parameters = training(instances, labels)

    # testing phase
    instances, labels = load_raw_data(test_file)
    logger.info("[Testing] predicting %d instances from %s", len(instances), test_file)
    predictions = []
    for instance in instances:
        result = predict(instance, parameters)
        if result not in [0, 1]:
            logging.error("The result must be either 0 or 1")
            sys.exit(1)

        predictions.append(result)

    logger.info("[Testing] finished: %d predicted abnormal, %d actual abnormal",
                predictions.count(1), labels.count(1))

    # report
    report(predictions, labels)
def command_line_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--training", required=True, metavar="<file path to the training dataset>", help="File path of the training dataset", default="training.csv")
    parser.add_argument("-u", "--testing", required=True, metavar="<file path to the testing dataset>", help="File path of the testing dataset", default="testing.csv")
    parser.add_argument("-l", "--log", help="Log level (DEBUG/INFO/WARNING/ERROR/CRITICAL)", type=str, default="INFO")
    parser.add_argument("-k", "--components", help="Number of Gaussian components per class and feature", type=int, default=N_COMPONENTS)
    parser.add_argument("--max-iter", help="Maximum number of EM iterations", type=int, default=MAX_ITER)
    args = parser.parse_args()
    return args

def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)

    global N_COMPONENTS, MAX_ITER
    N_COMPONENTS = args.components
    MAX_ITER = args.max_iter

    if not os.path.exists(args.training):
        logging.error("The training dataset does not exist: {}".format(args.training))
        sys.exit(1)

    if not os.path.exists(args.testing):
        logging.error("The testing dataset does not exist: {}".format(args.testing))
        sys.exit(1)

    run(args.training, args.testing)

if __name__ == "__main__":
    main()
