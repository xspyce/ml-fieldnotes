# ML Fieldnotes

How much can four chemical measurements tell us about a wine? This teaching package builds eleven NumPy estimators and applies them to three questions about proline, cultivar identity and unsupervised grouping. Each study includes its fitted results and figures, so you can read it before installing anything.

## Start with a question

| Notebook | Question and evaluation | Package implementations |
|---|---|---|
| [1 · Estimating proline](examples/01_estimating_proline.ipynb) | Can four assays estimate an amino-acid measurement? Compare validation MAE, then test against a median baseline and inspect cultivar-specific errors. | `linear_models.LinearRegression`, `trees.DecisionTreeRegressor`, `ensembles.GradientBoostingRegressor` |
| [2 · Identifying cultivars](examples/02_identifying_cultivars.ipynb) | How reliably can a laboratory recover the recorded cultivar? Evaluate balanced accuracy, class recall and confusion counts. | `linear_models.LogisticRegression`, `neural_networks.MLPClassifier`, `neighbors.KNeighborsClassifier`, `trees.DecisionTreeClassifier`, `ensembles.RandomForestClassifier` |
| [3 · Grouping wines](examples/03_grouping_wines.ipynb) | Do unlabeled wines form groups in a two-dimensional projection? Inspect variance, silhouette, density coverage and adjusted Rand agreement. | `decomposition.PCA`, `clustering.KMeans`, `clustering.DBSCAN` |

## Install from the project root

Use CPython 3.13 on macOS or Linux. In a fresh clone, create a virtual environment and install the pinned study, test and build dependencies. The editable package installation makes local changes visible to the notebooks. CI builds a regular installation from the same source.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps -e '.[study]'
python -m pip check
```

## Run the examples and checks

Open any file under `examples/` in VS Code with its Jupyter extension, select **Python Environments → .venv**, then **Run All**. The studies also work with a Jupyter frontend connected to the same environment. To validate and rerun them from the command line, use the last command below. It executes each notebook independently and preserves the checked-in outputs.

```bash
python -m unittest discover -s tests -v
ruff check .
python tools/check_notebooks.py
```

## Use the package directly

```python
from fieldnotes.linear_models import LinearRegression

model = LinearRegression().fit([[0], [1], [2]], [4, 7, 10])
print(model.predict([[3]]))  # [13.]
print(model.coef_, model.intercept_)
```

Import estimators from the seven model families under `src/fieldnotes/`. Inputs are dense, finite, two-dimensional numeric arrays with samples in rows. Supervised targets are one-dimensional. All estimators return themselves from `fit`. Fitted attributes use a trailing underscore. `predict` returns one value per query. Logit and neural classifiers also expose `predict_proba` in `classes_` order. PCA exposes `transform`. DBSCAN supplies training assignments in `labels_` and core rows in `core_sample_indices_`. Invalid data raise `ValueError` and inference before fitting raises `RuntimeError`. See the NumPy-style class and method docstrings for parameters, shapes and tie rules.

## Data and evaluation

The pinned scikit-learn package includes the UCI Wine dataset, so no separate download or account is needed. The study selects four features from observations by S. Aeberhard and M. Forina and uses the source data under CC BY 4.0. The original files can also be downloaded from the UCI record. [Data guide, download instructions and attribution](data/README.md) · [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine)

The supervised notebooks reserve test rows before exploration, select the model on validation rows and refit on development data. They report bootstrap intervals conditional on the fitted model. The clustering study uses a label-blind split, fits scaling and PCA on training rows, and distinguishes held-out centroid assignments from DBSCAN's training partition. Seeds are specified in the examples and stochastic estimators restart their generators on each fit.

## Design limits

- Dense NumPy calculations favor inspectability on small datasets. Neighbor search scans the training set, and DBSCAN's neighborhood storage can grow quadratically.
- Logit and the neural network use fixed-step, full-batch descent. Scale features and check convergence on a development split. The neural loss is nonconvex and separable logit data can produce growing weights.
- Tree depth bounds the model's ability to capture interactions. Forests vote on class labels. Boosted trees extend a squared-error model with shrunken residual corrections.
- PCA preserves variance, k-means favors compact groups and DBSCAN is sensitive to radius and sampling density. The dataset covers a single region, and its limited batch metadata constrains generalization.

## Repository guide

| Location | Contents |
|---|---|
| `src/fieldnotes/` | Shared validation and seven model families |
| `examples/` and `data/` | Three teaching notebooks, source record and license |
| `tests/` | Analytical checks, library comparisons and API contract tests |
| `tools/check_notebooks.py` | Notebook validation and execution |
| `pyproject.toml` and `requirements.lock` | Package metadata, direct dependencies and exact study environment |
| `.github/` | Push and pull-request checks and the author review template |
