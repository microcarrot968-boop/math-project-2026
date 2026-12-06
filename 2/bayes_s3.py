import os
import sys
import argparse
import logging
import time

logger = logging.getLogger(__name__)

FEATURE_NAMES = ['power', 'avg (temperature)', 'temperature range']
CLASS_NAMES = {0: "normal", 1: "abnormal"}

def training(instances, labels):
    # Step 1. Select features: Power + Average Temperature + Temperature Range
    X = [[row[7], row[1], row[2] - row[3]] for row in instances]

    start = time.time()
    logger.info("[Training] started: %d samples, %d feature(s) %s, model = Gaussian",
                len(X), len(FEATURE_NAMES), FEATURE_NAMES)

    # Step 2. Calculate prior, mean and variance for each class
    parameters = {}
    for c in [0, 1]:
        X_c = [row for row, label in zip(X, labels) if label == c]
        if not X_c:
            raise ValueError("Both classes must exist in training data")

        prior = len(X_c) / len(X)
        means = []
        variances = []

        for j in range(len(X[0])):
            values = [row[j] for row in X_c]
            mean = sum(values) / len(values)
            variance = sum((v - mean)**2 for v in values) / len(values)

            means.append(mean)
            # Prevent division by zero
            if variance < 1e-12:
                logger.warning("[Training] class %d, %s: variance %.3g clamped to 1e-12",
                               c, FEATURE_NAMES[j], variance)
            variances.append(max(variance, 1e-12))

        parameters[c] = (prior, means, variances)
        logger.info("[Training] class %d (%s): %d samples, prior P(y=%d) = %.4f",
                    c, CLASS_NAMES[c], len(X_c), c, prior)
        for name, m, v in zip(FEATURE_NAMES, means, variances):
            logger.info("[Training]   %-18s mean = %9.3f, variance = %10.3f (std = %.3f)",
                        name, m, v, v ** 0.5)

    logger.info("[Training] finished in %.2f ms", (time.time() - start) * 1000)
    return parameters

def predict(instance, parameters):
    import math

    # Step 1. Select the same features as training
    x = [instance[7], instance[1], instance[2] - instance[3]]

    # Step 2. Calculate Gaussian log probability for each class
    scores = {}
    for c in [0, 1]:
        prior, means, variances = parameters[c]
        score = math.log(prior)

        for j in range(len(x)):
            mean = means[j]
            variance = variances[j]
            score += -0.5 * math.log(2 * math.pi * variance)
            score -= (x[j] - mean)**2 / (2 * variance)

        scores[c] = score

    # Step 3. Return the class with the higher probability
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
    args = parser.parse_args()
    return args

def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)

    if not os.path.exists(args.training):
        logging.error("The training dataset does not exist: {}".format(args.training))
        sys.exit(1)

    if not os.path.exists(args.testing):
        logging.error("The testing dataset does not exist: {}".format(args.testing))
        sys.exit(1)

    run(args.training, args.testing)

if __name__ == "__main__":
    main()
