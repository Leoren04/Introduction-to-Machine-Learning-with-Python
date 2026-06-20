# Introduction to Machine Learning with Python

<a style="width: 400px" href="https://www.amazon.com/Introduction-Machine-Learning-Python-Scientists/dp/1449369413"><img alt="Introduction to Machine Learning with Python Cover" src="./cover.png" style="width: 400px; height: auto; padding: 10px;"></a>


**Original Authors:** Andreas C. Mueller & Sarah Guido

This repository contains the reproduced code, exercises, and notes based on the O'Reilly book *"Introduction to Machine Learning with Python"*. The primary goal of this project is to provide a working, up-to-date environment to run the examples provided in the book, addressing common compatibility issues with modern Python libraries.

## 📋 Table of Contents

- [Chapter Overview](#-chapter-overview)
- [Prerequisites](#-prerequisites)
- [Installation Guide](#-installation-guide)
  - [Option A: Conda (Recommended)](#option-a-conda-recommended)
  - [Option B: Python Virtual Environment](#option-b-python-virtual-environment)
- [Project Structure](#-project-structure)
- [Usage](#-usage)
- [Troubleshooting & Common Issues](#-troubleshooting--common-issues)
- [Dependencies](#-dependencies)
- [Acknowledgments](#-acknowledgments)

## 📖 Chapter Overview

This repository follows the book chapter by chapter. Below is a summary of what each notebook covers.

---

### Chapter 1 — Introduction ([`01.Introduction.ipynb`](./01.Introduction.ipynb))

An overview of machine learning and its place in the broader field of data science. This chapter introduces the essential Python libraries used throughout the book (`NumPy`, `SciPy`, `matplotlib`, `pandas`, `scikit-learn`, and `mglearn`), and walks through a complete end-to-end machine learning example — classifying iris species — to illustrate the typical workflow: loading data, building a model, making predictions, and evaluating performance.

**Key topics:** What is machine learning, supervised vs. unsupervised learning, the `scikit-learn` API, train/test split, k-Nearest Neighbors classifier.

---

### Chapter 2 — Supervised Learning ([`02_supervised_learning.ipynb`](./02_supervised_learning.ipynb))

A deep dive into the most widely used supervised learning algorithms for both classification and regression. Each algorithm is explained conceptually and then demonstrated on real and synthetic datasets, with a focus on understanding when to use each model and how to tune its key parameters.

**Key topics:** k-Nearest Neighbors, Linear Models (Ridge, Lasso, Logistic Regression, Linear SVM), Naive Bayes, Decision Trees, Random Forests, Gradient Boosting, Support Vector Machines (SVMs), Neural Networks (MLPs), and uncertainty estimates.

---

### Chapter 3 — Unsupervised Learning ([`03_unsupervised_learning.ipynb`](./03_unsupervised_learning.ipynb))

Explores algorithms that find structure in data without labeled outputs. This chapter covers preprocessing and scaling methods, dimensionality reduction techniques for visualization and compression, clustering methods to group similar data points, and topic modelling for text.

**Key topics:** Data preprocessing & scaling (`StandardScaler`, `MinMaxScaler`), PCA, NMF, t-SNE, k-Means clustering, Agglomerative clustering, DBSCAN.

---

### Chapter 4 — Representing Data and Feature Engineering ([`04.representing_data_and_engineering_features.ipynb`](./04.representing_data_and_engineering_features.ipynb))

Focuses on how the way data is represented has a large impact on model performance. This chapter covers strategies for transforming raw features — including categorical variables, continuous features, and text/time-series data — into representations that machine learning algorithms can better utilize.

**Key topics:** One-hot encoding, binning/discretization, polynomial features, interaction features, feature selection, automatic feature selection, expert-driven feature engineering on the Citibike dataset.

---

### Chapter 5 — Model Evaluation and Improvement ([`05.model_evaluation_and_improvement.ipynb`](./05.model_evaluation_and_improvement.ipynb))

Covers the rigorous methods needed to evaluate how well a model generalizes to unseen data and how to select the best model and hyperparameters. This chapter explains why cross-validation is preferred over a single train/test split and introduces the full suite of classification and regression metrics.

**Key topics:** Cross-validation strategies, `GridSearchCV`, `RandomizedSearchCV`, evaluation metrics (accuracy, precision, recall, F1, ROC-AUC), confusion matrices, classification reports, regression metrics (R², MSE).

---

### Chapter 6 — Algorithm Chains and Pipelines ([`06.algorithm_chains_and_pipelines.ipynb`](./06.algorithm_chains_and_pipelines.ipynb))

Introduces `scikit-learn` Pipelines as a clean and safe way to chain preprocessing steps and models together. This chapter shows how pipelines prevent data leakage during cross-validation and how to use `GridSearchCV` to tune parameters across the entire pipeline in one step.

**Key topics:** `Pipeline`, `make_pipeline`, parameter grids with pipelines, the general pipeline interface, avoiding data leakage.

---

### Chapter 7 — Working with Text Data ([`07.working_with_text_data.ipynb`](./07.working_with_text_data.ipynb))

Focuses on the specific challenges of working with natural language as input to machine learning models. Starting from raw text strings, this chapter covers how to represent text numerically and how to build and tune text classification pipelines, demonstrated on the IMDb movie review sentiment dataset.

**Key topics:** Bag-of-words, `CountVectorizer`, `TfidfVectorizer`, n-grams, stop words, text classification with Logistic Regression, model interpretation, Latent Dirichlet Allocation (LDA) for topic modelling.

---

### Chapter 8 — Wrapping Up ([`08.wrapping_up.ipynb`](./08.wrapping_up.ipynb))

A concise closing chapter that reflects on the machine learning workflow as a whole — from problem framing to deployment considerations. It offers practical guidance on how to approach a new machine learning problem, pitfalls to avoid, and pointers to resources for continued learning.

**Key topics:** The machine learning workflow, human-in-the-loop considerations, ethics in ML, next steps and further reading.

---

## 📋 Prerequisites

To ensure a smooth setup, please ensure you have the following installed on your system:

* **Python 3.9+**: While the book was written for earlier versions, this repo is tested on Python 3.9+.
* **Anaconda or Miniconda**: Highly recommended for data science environment management.
* **Git**: For version control.
* **Graphviz**: Required for visualizing decision trees (see Troubleshooting section).

## 🛠 Installation Guide

The book relies heavily on a custom helper library called `mglearn`, written by the authors to simplify plotting and data loading.

### Option A: Conda (Recommended)
Using Conda ensures that binary dependencies (like those needed for `numpy` and `scipy`) are handled correctly.

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/Leoren04/Introduction-to-Machine-Learning-with-Python.git](https://github.com/Leoren04/Introduction-to-Machine-Learning-with-Python.git)
    cd IntroductionMachineLearningwithpython
    ```

2.  **Create a dedicated environment:**
    ```bash
    conda create -n ml-book python=3.9
    ```

3.  **Activate the environment:**
    ```bash
    conda activate ml-book
    ```

4.  **Install core data science libraries:**
    ```bash
    conda install numpy pandas scikit-learn matplotlib jupyter seaborn
    ```

5.  **Install the book's helper library and utilities:**
    ```bash
    pip install mglearn imageio graphviz
    ```

### Option B: Python Virtual Environment
If you prefer using standard `pip`:

1.  **Create a virtual environment:**
    ```bash
    # Windows
    python -m venv venv
    # macOS/Linux
    python3 -m venv venv
    ```

2.  **Activate the environment:**
    ```bash
    # Windows
    .\venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## 📂 Project Structure

The repository is organized by chapter to mirror the book's progression:

```text
.
├── Chapter 01 - Introduction
│   └── 01_introduction.ipynb
├── Chapter 02 - Supervised Learning
│   └── 02_supervised_learning.ipynb
├── Chapter 03 - Unsupervised Learning
│   └── 03_unsupervised_learning.ipynb
├── Chapter 04 - Data Representation
│   └── 04_data_representation.ipynb
├── Chapter 05 - Model Evaluation
│   └── 05_model_evaluation.ipynb
├── Chapter 06 - Algorithm Chains and Pipelines
│   └── 06_pipelines.ipynb
├── Chapter 07 - Working with Text Data
│   └── 07_text_data.ipynb
├── data/                  # Local datasets (if not loaded from sklearn)
├── images/                # Generated plots and figures
├── README.md
└── requirements.txt

```

## 🚀 Usage

1. Activate your environment:
```bash
conda activate ml-book

```


2. Launch the Jupyter Notebook server:
```bash
jupyter notebook

```


3. Navigate to the specific chapter folder and open the `.ipynb` file.

## ⚠️ Troubleshooting & Common Issues

Since the book was published, `scikit-learn` has undergone significant updates. Here are common issues you might encounter:

### 1. `ModuleNotFoundError: No module named 'mglearn'`

**Cause:** The helper library is not installed.
**Fix:** Run `pip install mglearn` inside your active environment.

### 2. Graphviz Executable Not Found

**Issue:** When plotting Decision Trees, you get an error stating `GraphViz's executables not found`.
**Fix:** Installing the python library `graphviz` is not enough; you must install the system binary.

* **Windows:** Download the installer from the [Graphviz website](https://graphviz.org/download/), run it, and **ensure you check the box "Add Graphviz to PATH"**.
* **macOS:** `brew install graphviz`
* **Linux (Ubuntu/Debian):** `sudo apt-get install graphviz`

### 3. FutureWarnings and DeprecationWarnings

**Issue:** You see red warning boxes regarding "default values changing" or "functions being deprecated."
**Context:** The API of `scikit-learn` evolves. For example, the default value of `n_estimators` in Random Forest changed from 10 to 100 in newer versions.
**Fix:** These are generally safe to ignore for learning purposes. However, it is good practice to explicitly set parameters mentioned in the warnings to silence them.

### 4. `memory_profiler` or other minor missing libs

Some sections of the book use `memory_profiler`. Install it via:

```bash
pip install memory_profiler

```

## 📦 Dependencies

The core requirements for this project are listed below. If creating a `requirements.txt` file manually, include:

```text
numpy
pandas
scikit-learn>=1.0
matplotlib
mglearn
jupyter
imageio
graphviz

```

## 👏 Acknowledgments

* **Andreas C. Mueller & Sarah Guido**: For writing the excellent book that serves as the foundation for this code.
* **scikit-learn community**: For maintaining the library used throughout these examples.

For more information on the book, visit the [O'Reilly website](https://www.oreilly.com/library/view/introduction-to-machine/9781449369880/).

