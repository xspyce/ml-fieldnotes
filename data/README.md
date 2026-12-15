# Wine chemistry data

Stefan Aeberhard and M. Forina, *Wine* (1992), UCI Machine Learning Repository, DOI 10.24432/C5PC7J. The source contains 178 observations, 13 chemical features, three cultivar labels and no reported missing values. The wines were grown in one Italian region. UCI distributes the data under Creative Commons Attribution 4.0 International. Keep the attribution and indicate transformations when reusing the data or derived figures. [Dataset record](https://archive.ics.uci.edu/dataset/109/wine) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Obtain the same observations

Installing the pinned scikit-learn distribution installs the CSV used by each notebook. The loader returns numeric features and zero-based labels. The original file uses one-based labels and places the cultivar column first. To inspect the original records separately, use **Download** on the UCI page and unpack `wine.data` and `wine.names`. [Loader documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) · [Original archive](https://archive.ics.uci.edu/static/public/109/wine.zip)

```python
from sklearn.datasets import load_wine

wine = load_wine()
print(wine.data.shape, wine.feature_names, wine.target_names)
```

## How the studies use the measurements

| Field | Interpretation | Use |
|---|---|---|
| alcohol | Alcohol content | Predictor in all studies |
| malic_acid | Malic acid content | Predictor in all studies |
| flavanoids | Flavonoid content, using the loader's spelling | Predictor in all studies |
| color_intensity | Strength of measured color | Predictor in all studies |
| proline | Amount of the amino acid proline | Continuous response in study 1 |
| target | Anonymously numbered cultivar | Stratification and error audit in study 1, classification target in study 2, post-fit comparison in study 3 |

We select four columns to give the studies a common, interpretable feature space. Each notebook explains any centering, scaling, projection or partitioning it applies. UCI leaves the measurement units unspecified. Preserve its scale when interpreting absolute errors.

## Sampling and appropriate use

The observations describe wines. They contain no individual-level personal data. Cultivar counts are 59, 71 and 48, respectively. The source gives limited detail about producer, vintage, sampling and replicate measurements. Random splits estimate performance within this collection, and related batches across splits could make it optimistic. Authentication, pricing and fraud decisions would require separate validation across regions and production conditions.
