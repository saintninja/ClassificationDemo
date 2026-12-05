# Classification: k-NN, weighted k-NN, Parzen window, naive Bayes

> 🇷🇺 Русская версия документации находится [здесь](RadMeRU.md)

**Classification** is a C++23 project with four classifiers, tuned by cross-validation and optimization methods, and a Python script that draws ROC curves. Every algorithm reports **accuracy, precision, recall and F-value**. Spam filtering is supported out of the box: a message is turned into a vector of marks over all words of the dataset (1 - the word occurs in the message, 0 - it does not).

---

## Table of contents

- [Classification: k-NN, weighted k-NN, Parzen window, naive Bayes](#classification-k-nn-weighted-k-nn-parzen-window-naive-bayes)
  - [Table of contents](#table-of-contents)
  - [Features](#features)
  - [Requirements](#requirements)
  - [Project structure](#project-structure)
  - [Building](#building)
  - [Quick start](#quick-start)
  - [Program options (classification\_cli)](#program-options-classification_cli)
    - [Required options](#required-options)
    - [Optional options](#optional-options)
    - [Which options apply to which algorithm](#which-options-apply-to-which-algorithm)
    - [Exit codes](#exit-codes)
  - [Training and test sets](#training-and-test-sets)
  - [Text messages (SPAM / HAM)](#text-messages-spam--ham)
  - [Algorithms](#algorithms)
  - [Choosing K and the window width](#choosing-k-and-the-window-width)
  - [Quality metrics and the predictions file](#quality-metrics-and-the-predictions-file)
  - [ROC curves (scripts/roc\_curve.py)](#roc-curves-scriptsroc_curvepy)
  - [Test data](#test-data)
  - [Performance](#performance)
  - [Architecture and design patterns](#architecture-and-design-patterns)
  - [Troubleshooting](#troubleshooting)

---

## Features

- **Classic k-NN** - the distance is a Strategy: `euclidean`, `manhattan`, `chebyshev`, `cosine`, `mahalanobis`.
- **Weighted k-NN** - the weight function is a Strategy: `inverse`, `inverse-square`, `gaussian`, `dudani`, `rank` (and `uniform`, which is the classic k-NN).
- **k-NN with the Parzen window** - the kernel (window profile) is a Strategy: `rectangular` (default), `triangular`, `epanechnikov`, `quartic`, `gaussian`; the window shape is `square` (default), `round`, `diamond` or `ellipse`; the width is fixed or adaptive (distance to the (k+1)-th neighbor).
- **Naive Bayes** - Gaussian likelihood for numeric features, Bernoulli likelihood (with Laplace smoothing) for word marks.
- **K is chosen by stratified cross-validation** or set manually (`--k`).
- **The window width is chosen by optimization**: golden section search (after a coarse grid) or plain grid search, both on a logarithmic scale and driven by the cross-validation score.
- **Training and test sets** from two files or from one file split into two parts (stratified, reproducible).
- **Metrics**: accuracy, precision, recall, F-value for every class, macro and weighted averages, the confusion matrix.
- **Tokenizer** for messages (Latin and Cyrillic, UTF-8), vocabulary built from the training messages, binary word marks as features.
- **ROC / AUC** curves in Python (no scikit-learn needed; the result was cross-checked against scikit-learn).
- **Multi-threaded** prediction and tuning (`--threads`).
- **67 unit tests** (CTest); the classifiers were cross-checked against scikit-learn (k-NN, weighted k-NN, Gaussian and Bernoulli naive Bayes agree to 1e-10).

## Requirements

| Component            | Version / notes                                                          |
|----------------------|--------------------------------------------------------------------------|
| CMake                | ≥ 3.20                                                                   |
| C++ compiler         | C++23 with `std::expected` and `std::format`: GCC 13+, Clang 16+ (libstdc++ 13+ or libc++ 17+); threads are required (`std::jthread`) |
| Python (ROC script)  | 3.9+ with `numpy`, `pandas`, `matplotlib`                                |
| Third-party C++ libs | none                                                                     |

## Project structure

```
classification/
├── CMakeLists.txt
├── ReadMe.md                          # this file (English + Russian)
├── data/                              # iris.csv, breast_cancer.csv, spam_sample.csv
├── scripts/roc_curve.py               # ROC curves and AUC
├── include/classification/
│   ├── core/                          # Matrix, linear algebra, Cholesky, Result<T>, ParallelForRanges
│   ├── distance/                      # Strategy: DistanceMetric -> Euclidean, Manhattan, Chebyshev, Cosine, Mahalanobis
│   ├── io/                            # CSV reader/writer (quoted fields, delimiters)
│   ├── text/                          # Tokenizer, Vocabulary, BinaryBagOfWords
│   ├── data/                          # RawSamples, ClassEncoder, stratified split, FeatureExtractor (numeric / text)
│   ├── classifiers/                   # Classifier -> KnnClassifier, ParzenWindowClassifier, NaiveBayesClassifier
│   │                                  # Strategies: NeighborWeight, WindowKernel, WindowWidth, LikelihoodModel
│   ├── optimization/                  # Strategy: ScalarOptimizer -> GridSearch, GoldenSection
│   ├── tuning/                        # stratified folds, cross-validation of K and of the window width
│   ├── evaluation/                    # ConfusionMatrix, ClassificationReport
│   └── app/                           # command line, classifier builder, pipeline, report
├── src/                               # implementations (mirror include/) and main.cpp
└── tests/                             # unit and end-to-end tests (CTest)
```

## Building

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

- **Windows / Visual Studio**: `cmake -S . -B build`, `cmake --build build --config Release`, the program is `build\Release\classification_cli.exe`, tests: `ctest --test-dir build -C Release`.
- **Windows / MinGW (MSYS2)**: add `-G "MinGW Makefiles"`; the program is `build\classification_cli.exe`.
- CMake options: `-DCLASSIFICATION_CXX_STANDARD=23|26` (default 23), `-DCLASSIFICATION_BUILD_TESTS=ON|OFF`, `-DCLASSIFICATION_WARNINGS_AS_ERRORS=ON|OFF`.
- Install: `cmake --install build --prefix <dir>`.

## Quick start

```bash
# numeric data: weighted k-NN, k is chosen by cross-validation, 30% of the file is the test part
classification_cli --train data/iris.csv --test-fraction 0.3 --labels species --columns sepal_length,sepal_width,petal_length,petal_width --algorithm wknn --weight inverse --output predictions.csv

# messages: naive Bayes over word marks, separate training and test files
classification_cli --train sms_train.csv --test sms_test.csv --text-column message --labels label --algorithm bayes --output bayes.csv

# ROC curves of several runs in one picture
python scripts/roc_curve.py bayes.csv knn.csv --names "naive Bayes" "k-NN" --positive spam --save roc.png
```

---

## Program options (classification_cli)

```
classification_cli --train <file> (--test <file> | --test-fraction <f>) --labels <column>
                   (--columns <c1,c2,...> | --text-column <column>) [options]
classification_cli --help
```

Options are `--name value`; the flags without a value are `--no-header`, `--no-shuffle`, `--standardize`, `--no-lowercase`, `--no-numbers`.

### Required options

| Option                         | Description                                                              |
|--------------------------------|--------------------------------------------------------------------------|
| `--train <file>`               | CSV file with the training objects (or with all objects, see `--test-fraction`) |
| `--test <file>` **or** `--test-fraction <f>` | exactly one: a separate test file, or `0 < f < 1` - the part of the `--train` file that becomes the test set |
| `--labels <column>`            | column with the class of every object (any text or numbers)               |
| `--columns <c1,c2,...>` **or** `--text-column <column>` | exactly one: numeric feature columns (no spaces after commas) or the column with messages |

### Optional options

**Data and general**

| Option                    | Default     | Description                                                                |
|---------------------------|-------------|----------------------------------------------------------------------------|
| `--delimiter <c>`         | `,`         | field separator: one character, `tab`, `comma` or `semicolon`              |
| `--no-header`             | off         | the file has no header; columns are named `column1`, `column2`, ...        |
| `--no-shuffle`            | off         | split by file order: the last objects of every class become the test set   |
| `--standardize`           | off         | z-score numeric features (mean and deviation of the **training** set). Recommended for k-NN with different scales |
| `--output <file>`         | -           | write the true class, the predicted class and the class probabilities (input of `roc_curve.py`) |
| `--positive-class <name>` | 2nd class of a binary task, else none | class for the headline precision / recall / F-value; without it a multiclass task shows the macro average |
| `--seed <n>`              | `42`        | seed of the random generator (split, folds, tuning)                        |
| `--threads <n>`           | `0`         | number of threads, `0` - all cores                                         |

**Text features** (with `--text-column`)

| Option                    | Default     | Description                                                                |
|---------------------------|-------------|----------------------------------------------------------------------------|
| `--min-token-length <n>`  | `1`         | drop words shorter than `n` letters                                        |
| `--min-doc-freq <n>`      | `1`         | keep only words that occur in at least `n` training messages              |
| `--max-features <n>`      | `0`         | keep only the `n` most frequent words, `0` - all words                     |
| `--no-lowercase`          | off         | keep the case of letters                                                   |
| `--no-numbers`            | off         | digits are separators, not parts of words                                  |

**Algorithm**

| Option                    | Default     | Description                                                                |
|---------------------------|-------------|----------------------------------------------------------------------------|
| `--algorithm <name>`      | `knn`       | `knn`, `wknn`, `parzen` or `bayes`                                         |
| `--metric <name>`         | `euclidean` | distance of `knn` / `wknn`: `euclidean`, `manhattan`, `chebyshev`, `cosine`, `mahalanobis` (not for text: the covariance matrix of thousands of words is degenerate) |
| `--k <n>`                 | by cross-validation | number of neighbors; for `parzen` only with `--window-mode adaptive`  |
| `--k-max <n>`             | `25`        | largest k tried by cross-validation                                        |
| `--folds <n>`             | `5`         | number of cross-validation folds                                           |
| `--cv-score <name>`       | `accuracy`  | `accuracy` or `macro-f1`: the score that cross-validation maximizes        |
| `--tuning-sample <n>`     | `0`         | cross-validate on a stratified sample of `n` training objects (`0` - all); makes tuning faster |
| `--weight <name>`         | `inverse`   | `wknn`: `inverse`, `inverse-square`, `gaussian`, `dudani`, `rank`, `uniform` |
| `--kernel <name>`         | `rectangular` | `parzen`: `rectangular`, `triangular`, `epanechnikov`, `quartic`, `gaussian` |
| `--window-shape <name>`   | `square`    | `parzen`: `square` (Chebyshev), `round` (Euclidean), `diamond` (Manhattan), `ellipse` (Mahalanobis) |
| `--window-mode <name>`    | `fixed`     | `parzen`: `fixed` width `h`, or `adaptive` width = distance to the (k+1)-th neighbor |
| `--window-width <h>`      | optimized   | `parzen`, fixed mode: the width; without it the width is optimized         |
| `--width-optimizer <name>`| `golden`    | `golden` (coarse grid + golden section) or `grid`                          |
| `--width-min <h>`, `--width-max <h>` | from the data | search interval of the width. Default: from half of the 10th percentile of nearest-neighbor distances to the median pairwise distance |
| `--nb-model <name>`       | `bernoulli` for text, else `gaussian` | `bayes`: `gaussian` or `bernoulli`        |
| `--smoothing <a>`         | `1`         | `bayes`: Laplace smoothing of the Bernoulli model                          |

### Which options apply to which algorithm

| Option                                   | `knn` | `wknn` | `parzen` | `bayes` |
|------------------------------------------|:-----:|:------:|:--------:|:-------:|
| `--metric`                               | yes   | yes    | - (see `--window-shape`) | - |
| `--k`, `--k-max`, `--folds`, `--cv-score`, `--tuning-sample` | yes | yes | adaptive mode, width search | - |
| `--weight`                               | -     | yes    | -        | -       |
| `--kernel`, `--window-*`, `--width-*`    | -     | -      | yes      | -       |
| `--nb-model`, `--smoothing`              | -     | -      | -        | yes     |

An option that does not belong to the chosen algorithm is rejected with an explanation.

### Exit codes

| Code | Meaning                                                                |
|------|------------------------------------------------------------------------|
| `0`  | success (or `--help`)                                                  |
| `1`  | runtime error: file not found, unknown column, non-numeric value, parameters that do not fit the data (message in stderr) |
| `2`  | wrong command line: unknown option, missing value, missing or conflicting options (usage is printed) |

## Training and test sets

- **Two files**: `--train train.csv --test test.csv`. Both files need the same columns. The classes of the test file may be a subset of the training classes.
- **One file**: `--train all.csv --test-fraction 0.2`. The split is **stratified** (every class is divided in the same proportion, at least one object stays in each part) and **reproducible** (`--seed`). With `--no-shuffle` the file order is kept: the tail of every class is the test part.
- Rows with missing values (an empty cell, `NA`, `N/A`, `NaN`, `null`) in the selected columns or in the label column are skipped; their number is printed.
- The features are fitted on the training part only: the standardization statistics and the vocabulary never see the test objects.

## Text messages (SPAM / HAM)

Input: a CSV (or TSV with `--delimiter tab`) with the message column and the class column. Quoted fields with commas, doubled quotes and line breaks inside messages are supported; the files may have UTF-8 BOM, `CRLF` and invalid bytes (a byte that is not valid UTF-8 acts as a separator). Files without a header: `--no-header`, then the columns are `column1`, `column2`, ...

```bash
classification_cli --train spam.csv --test-fraction 0.2 --text-column message --labels label --algorithm bayes --positive-class spam
```

How a message becomes a feature vector:

1. **Tokenizer** - splits a message into words: sequences of letters (Latin, Cyrillic) and digits; everything else (spaces, punctuation, emoji, bytes that are not valid UTF-8) separates words. Words are lowercased (`--no-lowercase` keeps the case). `Win, WIN!` gives `win`, `win`.
2. **Vocabulary** - the list of all words of the **training** messages (optionally limited by `--min-doc-freq`, `--max-features`), ordered by the number of messages with the word.
3. **Marks** - a message is a vector with one position per vocabulary word: `1` if the word occurs in the message, `0` if not (the number of occurrences does not matter). Words that are not in the vocabulary are ignored.

For text use `naive Bayes` (Bernoulli model), or `knn` / `wknn` with `--metric cosine`.

## Algorithms

| Algorithm | How a test object `x` is classified |
|-----------|-------------------------------------|
| **k-NN** (`knn`) | the `k` nearest training objects vote with equal weights; a tie is resolved by the class of the nearest neighbor |
| **Weighted k-NN** (`wknn`) | the vote of the neighbor number `i` (distance `d_i`) has the weight `w(d_i)`: `inverse` = 1/d, `inverse-square` = 1/d², `gaussian` = exp(-½(d/d_k)²), `dudani` = (d_k − d_i)/(d_k − d_1), `rank` = (k − i)/k, where `d_1`, `d_k` are the nearest and the farthest of the `k` distances |
| **Parzen window** (`parzen`) | every training object inside the window of width `h` votes with the weight `K(d/h)`, `K` is the kernel. The window is open (`d < h`). The shape of the window is defined by the distance: `square` = hypercube (Chebyshev), `round` = ball (Euclidean), `diamond` = Manhattan, `ellipse` = Mahalanobis. If the window is empty, the most frequent training class is returned (the report counts such objects) |
| **Naive Bayes** (`bayes`) | `argmax P(c) · Π P(feature ∣ c)`; `gaussian`: normal density per feature, `bernoulli`: probability of the mark `1` with Laplace smoothing |

The class probabilities (shares of the weights, posterior probabilities) go to the `--output` file and are used for the ROC curves.

## Choosing K and the window width

- **K (`knn`, `wknn`, adaptive `parzen`)**: unless `--k` is given, stratified `--folds`-fold cross-validation tries `k = 1..--k-max` and takes the best pooled score (`--cv-score`); ties are resolved in favour of the smaller `k`. The report lists the score of every `k`.
- **Window width (`parzen`, fixed mode)**: unless `--window-width` is given, the width is a one-dimensional optimization problem: the objective is the cross-validation score as a function of `h`, the search is carried out on a logarithmic scale.
  - `golden` (default) - a coarse grid of 15 points finds the neighbourhood of the maximum, then the golden section search refines it; the best point of all evaluations is returned.
  - `grid` - 40 logarithmically spaced points.
  - The search interval is taken from the data (see `--width-min`, `--width-max`). If the best width lies on the border of the interval, the report says so - widen the interval.
- With `--tuning-sample n` the cross-validation uses only a stratified sample of the training set, which is much faster for large data.

## Quality metrics and the predictions file

For the test set the program prints **accuracy**, **precision**, **recall** and **F-value** (F1). With two classes the headline values belong to the positive class (`--positive-class`, by default the second class in alphabetical order, e.g. `spam` for `ham`/`spam`); otherwise they are the macro averages. Below the headline come the table per class (with `macro` and `weighted` averages) and the confusion matrix. A class that is never predicted has precision 0.

Example (real output):

```
Classifier:      weighted k-NN (k=8, weight: inverse, metric: euclidean)
Features:        numeric features: 4 (4 columns)
Objects:         training 105, test 45 (rows skipped because of missing values: 0)
Classes:         3 (setosa, versicolor, virginica)
Tuning:          k = 8 (cross-validation score 0.9810; 5-fold cross-validation over k = 1..25; 25 evaluations)
Accuracy:        1.0000
Precision:       1.0000  (macro average)
Recall:          1.0000  (macro average)
F-value:         1.0000  (macro average)
```

`--output predictions.csv` has the columns `true`, `predicted` and `score_<class>` (the probability of every class), one row per test object.

## ROC curves (scripts/roc_curve.py)

```
python scripts/roc_curve.py <predictions.csv> [more files] [--names N1 N2 ...] [--positive CLASS] [--save FILE]
```

| Argument / option          | Required | Description                                                              |
|----------------------------|:--------:|--------------------------------------------------------------------------|
| `predictions` (one or more) | yes     | files written by `classification_cli --output`                           |
| `--names <n1> <n2> ...`    | no       | legend names, one per file (default: the file names)                     |
| `--positive <class>`       | no       | class treated as positive (one-vs-rest). Default for two classes: the second class in alphabetical order |
| `--save <file>`            | no       | save the picture (`.png`, `.pdf`, `.svg`); without it a window opens     |

- Two classes: one curve per file. More than two classes: for a single file one curve per class (one-vs-rest) plus the macro average; for several files the macro averages are compared (or one class with `--positive`).
- The AUC of every curve is in the legend and in the console. The curve and the AUC use all distinct score thresholds (ties are handled), no scikit-learn is needed.

## Test data

| File                    | Content                                                                    |
|-------------------------|----------------------------------------------------------------------------|
| `data/iris.csv`         | 150 objects, 4 numeric features, 3 classes (Iris, from scikit-learn)       |
| `data/breast_cancer.csv`| 569 objects, 30 numeric features, 2 classes `malignant` / `benign` (from scikit-learn) |
| `data/spam_sample.csv`  | 350 **synthetic** messages `ham` / `spam` generated for the tests (commas and quotes inside messages); replace with your own dataset |

## Performance

The distances are computed by brute force, so the time grows as `objects × objects × features`. Reference (one core, 4458 training messages, 1114 test messages, vocabulary of 2000 words): about 10 s for the prediction of k-NN with the Euclidean distance, 16 s with the cosine distance. With 8000 words it is about 70 s. Tips: use all cores (`--threads`, the default), limit the vocabulary (`--max-features 2000`), limit the tuning (`--tuning-sample 1500`, `--k-max 15`), or use naive Bayes (a fraction of a second).

## Architecture and design patterns

| Pattern / technique | Where                                                                          |
|---------------------|--------------------------------------------------------------------------------|
| **Strategy**        | `DistanceMetric`, `NeighborWeight`, `WindowKernel`, `WindowWidth`, `LikelihoodModel`, `ScalarOptimizer`, `FeatureExtractor` |
| **Factory**         | `MakeMetric`, `MakeWeight`, `MakeKernel`, `MakeLikelihood`, `MakeOptimizer`, `BuildClassifier` |
| **Facade**          | `RunPipeline`: reading, splitting, features, tuning, fitting, prediction, evaluation, output |
| **Shared voting code** | `VoteByNeighbors`, `VoteByWindow` are used by the classifiers and by cross-validation, so the tuned model and the final model behave identically |
| **`std::expected`** | errors of files and of the command line are values, invalid parameters of algorithms are exceptions |

Adding a new weight function: derive from `NeighborWeight`, add the value to `WeightKind`, `ParseWeightKind` and `MakeWeight`. A new kernel, distance, likelihood or optimizer is added the same way.

## Troubleshooting

- **`give exactly one of --test <file> and --test-fraction <fraction>`.** Choose a separate test file or a fraction of the training file.
- **`option --weight is used only with --algorithm wknn`** (and similar). The option does not belong to the chosen algorithm, see the table above.
- **`label column '...' not found`.** `--labels` must match the header exactly; for a file without a header use `--no-header` and the names `column1`, `column2`, ...
- **`the vocabulary is empty`.** The messages contain no words (check `--text-column` and the delimiter).
- **Accuracy of k-NN is low on numeric data.** Features of different scales: add `--standardize`.
- **Parzen window: `Empty windows: N test objects ...`.** The window is too narrow for these objects; widen it (`--width-max`) or use `--window-mode adaptive`.
- **`the best width is on the border of the search interval`.** Widen the interval with `--width-min` / `--width-max`.
- **`too many objects for the window width search`.** Add `--tuning-sample 3000`.
- **`the training set is too small for cross-validation`.** Give `--k` manually or more training objects.
- **Compiler errors about `std::expected`, `std::format` or `std::jthread`.** Use GCC 13+ or Clang 16+ with a recent standard library. On Windows install MSYS2 `mingw-w64-x86_64-gcc` (the threads variant is `posix`).
- **ROC script: `ModuleNotFoundError`.** `pip install numpy pandas matplotlib`. No window on a server: use `--save`.