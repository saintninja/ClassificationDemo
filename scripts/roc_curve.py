#!/usr/bin/env python3
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCORE_PREFIX = "score_"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw ROC curves and compute AUC from classification_cli predictions.")
    parser.add_argument("predictions", nargs="+", help="CSV files written by classification_cli --output")
    parser.add_argument("--names", nargs="+", help="legend names of the files (default: file names)")
    parser.add_argument("--positive", help="class treated as positive (one-vs-rest)")
    parser.add_argument("--save", metavar="FILE", help="save the picture instead of opening a window")
    return parser.parse_args()


def roc_curve(is_positive: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positives = int(is_positive.sum())
    negatives = is_positive.size - positives
    if positives == 0 or negatives == 0:
        raise ValueError("the ROC curve needs objects of the positive class and of the other classes")
    order = np.argsort(-scores, kind="mergesort")
    sorted_positive = is_positive[order]
    sorted_scores = scores[order]
    last_of_tie = np.r_[np.where(np.diff(sorted_scores))[0], sorted_scores.size - 1]
    true_positives = np.cumsum(sorted_positive)[last_of_tie]
    false_positives = (1 + last_of_tie) - true_positives
    return (np.r_[0.0, false_positives / negatives], np.r_[0.0, true_positives / positives])


def area_under_curve(false_positive_rate: np.ndarray, true_positive_rate: np.ndarray) -> float:
    widths = np.diff(false_positive_rate)
    heights = (true_positive_rate[1:] + true_positive_rate[:-1]) / 2.0
    return float(np.sum(widths * heights))


def load_predictions(path: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    table = pd.read_csv(path, dtype={"true": str, "predicted": str})
    score_columns = [column for column in table.columns if column.startswith(SCORE_PREFIX)]
    if "true" not in table or not score_columns:
        raise ValueError(f"{path}: columns 'true' and 'score_<class>' are required")
    classes = [column[len(SCORE_PREFIX):] for column in score_columns]
    return table["true"].to_numpy(str), classes, table[score_columns].to_numpy(float)


def one_vs_rest(true_labels: np.ndarray, classes: list[str], scores: np.ndarray, class_name: str):
    if class_name not in classes:
        raise ValueError(f"unknown class '{class_name}', available: {', '.join(classes)}")
    column = classes.index(class_name)
    false_positive_rate, true_positive_rate = roc_curve(true_labels == class_name, scores[:, column])
    return false_positive_rate, true_positive_rate, area_under_curve(false_positive_rate, true_positive_rate)


def macro_average(curves: list[tuple[np.ndarray, np.ndarray, float]]):
    grid = np.unique(np.concatenate([curve[0] for curve in curves]))
    mean_rate = np.mean([np.interp(grid, curve[0], curve[1]) for curve in curves], axis=0)
    return grid, mean_rate, float(np.mean([curve[2] for curve in curves]))


def main() -> int:
    arguments = parse_arguments()
    names = arguments.names or [os.path.splitext(os.path.basename(path))[0] for path in arguments.predictions]
    if len(names) != len(arguments.predictions):
        print("The number of --names must equal the number of files.", file=sys.stderr)
        return 1

    figure, axes = plt.subplots(figsize=(7, 6))
    try:
        for path, name in zip(arguments.predictions, names):
            true_labels, classes, scores = load_predictions(path)
            if arguments.positive or len(classes) == 2:
                positive = arguments.positive or classes[-1]
                fpr, tpr, auc = one_vs_rest(true_labels, classes, scores, positive)
                axes.plot(fpr, tpr, linewidth=2, label=f"{name}, class {positive} (AUC = {auc:.4f})")
                print(f"{name}: AUC({positive} vs rest) = {auc:.6f}")
                continue
            curves = [one_vs_rest(true_labels, classes, scores, class_name) for class_name in classes]
            if len(arguments.predictions) == 1:
                for class_name, curve in zip(classes, curves):
                    axes.plot(curve[0], curve[1], linewidth=1, alpha=0.7,
                              label=f"class {class_name} (AUC = {curve[2]:.4f})")
                    print(f"{name}: AUC({class_name} vs rest) = {curve[2]:.6f}")
            fpr, tpr, auc = macro_average(curves)
            axes.plot(fpr, tpr, linewidth=2.5, label=f"{name}, macro-average (AUC = {auc:.4f})")
            print(f"{name}: macro-average AUC = {auc:.6f}")
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    axes.plot([0, 1], [0, 1], linestyle="--", color="gray", label="chance")
    axes.set_xlabel("False positive rate")
    axes.set_ylabel("True positive rate")
    axes.set_title("ROC curve")
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 1.02)
    axes.grid(True, alpha=0.3)
    axes.legend(loc="lower right")
    if arguments.save:
        figure.savefig(arguments.save, dpi=150, bbox_inches="tight")
        print(f"Saved to {arguments.save}")
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
