---
title: "The ML Pipeline in Code"
subtitle: "Libraries, preprocessing, evaluation and serving. One skeleton, read end to end."
date: "December 2026"
---

# 0. How to use this guide

Almost every ML project follows the same skeleton. The library changes. The steps do not.

1. Load the data and check its shape
2. Split into train and test
3. Preprocess: turn raw data into numbers
4. Pick a model
5. Train
6. Evaluate
7. Tune
8. Save and serve

The chapters follow these steps. All code uses one small example dataset, so you can run it top to bottom in one Python file or notebook. Blocks marked `# not run here` need extra installs or a GPU.

**Install for the runnable parts:**

```bash
pip install numpy pandas scikit-learn matplotlib torch transformers onnx onnxruntime
```

## How to read any ML code

When you open someone else's ML code, look for these five things, in this order:

1. **Data.** Where does it come from and what shape is it? (`read_csv`, `Dataset`, `load_dataset`)
2. **Numbers.** How is it turned into numbers? (scaler, encoder, vectorizer, tokenizer)
3. **Model.** One class name in scikit-learn. An `nn.Module` in PyTorch. A `from_pretrained` call in Hugging Face.
4. **Training.** `.fit()`, or a loop with `backward()` and `step()`.
5. **Measurement.** Which metric, on which data split?

Everything else is plumbing. If you can answer those five, you understand the code.

## Which library does what

- **NumPy:** arrays. Everything else is built on it.
- **pandas:** tables with named columns. Loading and cleaning.
- **scikit-learn:** classic ML. Preprocessing, models, metrics, tuning. One shared API.
- **XGBoost / LightGBM:** fast gradient-boosted trees. Best for many table problems.
- **PyTorch:** deep learning. Tensors on GPU, autograd, you write the training loop.
- **TensorFlow / Keras:** Google's deep learning stack. Same ideas, `model.fit()` hides the loop.
- **Hugging Face transformers:** download pretrained models and tokenizers. Fine-tune them.
- **ONNX / onnxruntime:** export a trained model to a file and run it fast anywhere.
- **vLLM, SGLang, TensorRT-LLM:** serve large language models efficiently.
- **MLflow / Weights & Biases:** track experiments: params, metrics, models.

# 1. Data and shapes

Most bugs in ML code are shape bugs. Always know the shape of what you hold.

**Convention:** `X` is the features, shape `(n_samples, n_features)`. `y` is the labels, shape `(n_samples,)`.

Our running example is a fake customer table. It has numeric columns, one text category, some missing values and an imbalanced target (20% positive). Real data looks like this.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

X_num, y = make_classification(
    n_samples=2000, n_features=6, n_informative=4,
    weights=[0.8, 0.2], random_state=0,
)
df = pd.DataFrame(X_num, columns=[f"f{i}" for i in range(6)])
rng = np.random.default_rng(0)
df["city"] = rng.choice(["berlin", "munich", "hamburg"], size=len(df))
df.loc[rng.random(len(df)) < 0.05, "f0"] = np.nan   # 5% missing
df["target"] = y

print(df.shape)                 # (2000, 8)
print(df.dtypes)                # float64 columns, one object column
print(df.head())
print(df.isna().sum())          # missing values per column
print(df["target"].value_counts(normalize=True))   # class balance
print(df.describe())            # mean, std, min, max per numeric column
```

**What to check first on any new dataset:**

- `shape`: how many rows and columns.
- `dtypes`: numbers stored as text are a classic bug.
- `isna().sum()`: where the holes are.
- `value_counts()` on the target: is it imbalanced? This decides your metric later.
- `describe()`: odd min or max values often mean bad data.

**NumPy basics you need to read code:**

```python
a = np.arange(12).reshape(3, 4)   # shape (3, 4)
print(a.shape, a.dtype)
print(a[:, 0])                    # first column, shape (3,)
print(a.mean(axis=0))             # mean of each column, shape (4,)
print(a.mean(axis=1))             # mean of each row, shape (3,)
print((a - a.mean(axis=0)).shape) # broadcasting: (3,4) - (4,) works
```

`axis=0` means "go down the rows" (result per column). `axis=1` means "go across the columns" (result per row).

# 2. Splitting the data

The test set is your stand-in for the future. The model must never learn from it. Not in training, not in preprocessing, not in tuning.

```python
from sklearn.model_selection import train_test_split

X = df.drop(columns="target")
y = df["target"]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    stratify=y,         # keep the same class mix in both parts
    random_state=0,     # same split every run
)
print(X_tr.shape, X_te.shape)   # (1600, 7) (400, 7)
```

**Three splits, not two.** If you tune hyperparameters, you need data for that too. Either split off a validation set, or use cross-validation on the training set (chapter 7). The test set is touched once, at the end.

**Pick the split that matches reality:**

- **Random + stratified:** the default for independent samples.
- **Time-based:** train on the past, test on the future. Use for anything with dates. A random split here leaks the future into training. Use `TimeSeriesSplit`.
- **Group-based:** if one user has many rows, all their rows go to the same side. Otherwise the model memorises users. Use `GroupKFold`.

**Data leakage** is when information from the test set, or from the future, sneaks into training. It gives great scores that collapse in production. The most common cause is fitting preprocessing on all data before splitting. The next chapter shows how to avoid it.

# 3. Preprocessing

Models only eat numbers. Preprocessing turns raw columns into a numeric matrix. In scikit-learn every preprocessor has the same API:

- `.fit(X_train)` learns something from training data (a mean, a vocabulary, a list of categories).
- `.transform(X)` applies it.
- `.fit_transform(X_train)` does both.

**The golden rule:** fit on training data only. Then only `transform` validation and test data.

## 3.1 Missing values

```python
from sklearn.impute import SimpleImputer

imp = SimpleImputer(strategy="median")    # also "mean", "most_frequent", "constant"
f0_filled = imp.fit_transform(X_tr[["f0"]])
print(imp.statistics_)                    # the median it learned from TRAIN only
```

Options: drop rows (only if few), fill with median or mode, or let the model handle it. `HistGradientBoostingClassifier`, XGBoost and LightGBM handle NaN natively. Adding a "was missing" flag column (`SimpleImputer(add_indicator=True)`) can help, because missingness often carries information.

## 3.2 Scaling numeric columns

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

sc = StandardScaler()               # result: mean 0, std 1 per column
print(sc.fit_transform(X_tr[["f1", "f2"]]).std(axis=0).round(2))
```

**Which models need scaling?**

- **Need it:** linear and logistic regression (with regularisation), SVM, k-nearest neighbours, neural networks, PCA. They use distances or penalise weight size. Without scaling, big-valued columns dominate.
- **Don't need it:** decision trees, random forests, gradient boosting. They only ask "is value above threshold?" Scaling does not change the answer.

`StandardScaler` is the default. `MinMaxScaler` squeezes to [0, 1]. `RobustScaler` uses median and IQR, so outliers hurt less.

## 3.3 Categorical columns

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

ohe = OneHotEncoder(handle_unknown="ignore")   # unseen city at test time -> all zeros
print(ohe.fit_transform(X_tr[["city"]]).toarray()[:3])
print(ohe.get_feature_names_out())
```

- **One-hot:** one 0/1 column per category. The safe default for linear models and neural nets. Bad when there are thousands of categories.
- **Ordinal:** categories become 0, 1, 2. Right for ordered things (small < medium < large). Fine for trees even when unordered.
- **Target encoding** (`TargetEncoder`): replace each category with the average target for it. Strong for many categories. It leaks easily, so scikit-learn's version uses internal cross-fitting.

## 3.4 Putting it together: ColumnTransformer + Pipeline

Real tables need different steps per column type. `ColumnTransformer` routes columns. `Pipeline` chains steps. Together they make preprocessing part of the model. Then `fit` only ever sees training data, even inside cross-validation. **This is how you avoid leakage by construction.**

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

num_cols = [f"f{i}" for i in range(6)]
cat_cols = ["city"]

num_prep = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
prep = ColumnTransformer([
    ("num", num_prep, num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

Xt = prep.fit_transform(X_tr)
print(Xt.shape)                       # (1600, 9) = 6 numeric + 3 one-hot
print(prep.get_feature_names_out())
```

Parameter names inside pipelines use double underscores: `step__substep__param`. Example: `prep__num__impute__strategy`. You will see this everywhere in tuning code.

## 3.5 Class imbalance

Our target is 80/20. Options, from simplest:

1. **Use the right metric** (chapter 5). Accuracy lies on imbalanced data.
2. **Class weights:** `LogisticRegression(class_weight="balanced")`. Mistakes on the rare class cost more. Most scikit-learn models support it.
3. **Move the decision threshold** (chapter 6). Often the best fix.
4. **Resampling:** oversample the rare class (SMOTE in the `imbalanced-learn` library) or undersample the common one. Only resample the training set, never the test set.

## 3.6 Text preprocessing

Text needs its own preprocessing. There are two families.

**Bag of words (scikit-learn).** Count words, ignore order.

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

docs = ["the cat sat", "the cat sat on the mat", "dogs chase cats"]
cv = CountVectorizer()
print(cv.fit_transform(docs).toarray())
print(cv.get_feature_names_out())

tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
M = tf.fit_transform(docs)
print(M.shape, type(M).__name__)      # sparse matrix: most entries are zero
```

**TF-IDF** = term frequency x inverse document frequency. A word scores high if it is frequent in this document and rare across all documents. "the" gets a low weight. "mat" gets a high one.

**The important parameters:**

- `ngram_range=(1, 2)`: also use word pairs. "not good" becomes a feature, so you catch negation and phrases.
- `min_df=2`: ignore terms seen in fewer than 2 documents (typos, noise).
- `max_df=0.9`: ignore terms in over 90% of documents (too common to help).
- `sublinear_tf=True`: use `1 + log(count)`. Saying a word ten times is not ten times as meaningful.
- `analyzer="char_wb", ngram_range=(3, 5)`: character n-grams. Robust to typos, word forms and code snippets.
- `max_features`: cap the vocabulary size.

**Subword tokenisation (transformers).** Neural language models split text into subword pieces from a fixed vocabulary. Rare words become several pieces. Nothing is ever "out of vocabulary".

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
print(tok.tokenize("Tokenization is unbelievably useful"))
enc = tok(["short text", "a somewhat longer piece of text"],
          padding=True, truncation=True, max_length=16, return_tensors="pt")
print(enc["input_ids"].shape)         # (2, seq_len): one row of token ids per text
print(enc["attention_mask"])          # 1 = real token, 0 = padding
```

**Go deeper:** Jurafsky & Martin, *Speech and Language Processing*, chapters on words, tokens and vector semantics. Kuhn & Johnson, *Feature Engineering and Selection*, for tables.

# 4. Models: which one, and why

## 4.1 The shared scikit-learn API

Every model has `fit`, `predict`, `predict_proba` (classifiers) and `score`. So you can swap models in one line.

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

models = {
    "dummy (always majority)": DummyClassifier(strategy="most_frequent"),
    "logistic regression": LogisticRegression(max_iter=1000),
    "k-nearest neighbours": KNeighborsClassifier(n_neighbors=15),
    "random forest": RandomForestClassifier(n_estimators=300, random_state=0),
    "gradient boosting": HistGradientBoostingClassifier(random_state=0),
}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    pipe.fit(X_tr, y_tr)
    print(f"{name:<26} accuracy {pipe.score(X_te, y_te):.3f}")
```

Typical output: dummy 0.80, logistic regression 0.84, kNN 0.91, random forest 0.93, boosting 0.92.

Notice that the dummy model scores 0.80 by always saying "no". That is why you **always run a dummy baseline** and why accuracy alone is misleading. Chapter 5 fixes this.

Logistic regression barely beats the dummy here. This data has non-linear patterns, and a linear model can only draw a straight boundary. Trees and kNN can bend. On sparse text it is often the other way around (4.2).

## 4.2 Choosing a model

- **Logistic / linear regression.** Fast, stable, interpretable (one weight per feature). Strong when features are many and sparse (text) or when the signal is roughly linear. Always your first baseline. Key param: `C` (inverse regularisation, smaller = simpler model).
- **Naive Bayes** (`MultinomialNB`). Very fast. Surprisingly strong on short text with little data.
- **Linear SVM** (`LinearSVC`). Like logistic regression, often a bit better on text. No probabilities by default.
- **k-nearest neighbours.** Predicts from the closest training points. Needs scaling. Slow at prediction time on big data. Good with embeddings.
- **Random forest.** Many decision trees on random subsets, averaged. Robust, little tuning, handles mixed features. Key params: `n_estimators`, `max_depth`, `min_samples_leaf`.
- **Gradient boosting** (XGBoost, LightGBM, `HistGradientBoostingClassifier`). Trees built one after another, each fixing the last one's errors. **Usually the best on tabular data.** Key params: `learning_rate`, `n_estimators` / `max_iter`, `max_depth`, `min_child_weight` / `min_samples_leaf`.
- **Neural networks.** Best for images, audio, raw text and huge datasets. On normal tables they usually lose to boosting.
- **Pretrained transformers.** Best for text meaning when you can afford the compute. Fine-tune on your labels (chapter 9).

**Rules of thumb:**

- Table with rows and columns: gradient boosting first, logistic regression as baseline.
- Text with few labels or a tight latency budget: TF-IDF + logistic regression or linear SVM.
- Text where meaning matters more than keywords: fine-tuned transformer.
- Images, audio: pretrained neural network.

**Why TF-IDF + a linear model is so hard to beat on text:** text features are high-dimensional and sparse. In very high dimensions, classes are often nearly linearly separable. A linear model needs one weight per term, trains in seconds, and regularisation stops it from overfitting. Word pairs (bigrams) add a lot for little cost. Wang & Manning showed that simple versions of this (NB features + SVM, "NBSVM") match or beat far more complex models on many text tasks.

**Why trees beat neural nets on tables:** tables have irregular, non-smooth patterns and many uninformative columns. Trees split on one feature at a time, so they ignore useless columns and model sharp jumps easily. Neural nets prefer smooth functions. (Grinsztajn et al. 2022.)

**Go deeper:** Wang & Manning, "Baselines and Bigrams" (2012). Grinsztajn et al., "Why do tree-based models still outperform deep learning on tabular data?" (2022). Joulin et al., "Bag of Tricks for Efficient Text Classification" (fastText, 2016).

# 5. Evaluation

## 5.1 Metrics for classification

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score, log_loss, brier_score_loss,
)

clf = Pipeline([("prep", prep),
                ("model", LogisticRegression(max_iter=1000))]).fit(X_tr, y_tr)
pred = clf.predict(X_te)                  # hard labels: 0 or 1
proba = clf.predict_proba(X_te)[:, 1]     # probability of class 1

print(confusion_matrix(y_te, pred))       # rows = truth, columns = prediction
print(classification_report(y_te, pred, digits=3))
print("ROC-AUC  ", round(roc_auc_score(y_te, proba), 3))
print("PR-AUC   ", round(average_precision_score(y_te, proba), 3))
print("log loss ", round(log_loss(y_te, proba), 3))
print("Brier    ", round(brier_score_loss(y_te, proba), 3))
```

**Read the confusion matrix first.** For binary problems it is:

```text
                 predicted 0       predicted 1
actual 0         true negative     false positive
actual 1         false negative    true positive
```

**What each metric means:**

- **Accuracy:** share of correct predictions. Misleading when classes are imbalanced.
- **Precision:** of the items I flagged positive, how many were right? Matters when false alarms are expensive.
- **Recall:** of the real positives, how many did I catch? Matters when misses are expensive (fraud, disease).
- **F1:** harmonic mean of precision and recall. One number when both matter.
- **ROC-AUC:** chance that a random positive gets a higher score than a random negative. Threshold-free. Can look too good on heavy imbalance.
- **PR-AUC** (average precision): area under the precision-recall curve. Better than ROC-AUC when positives are rare.
- **Log loss:** punishes confident wrong probabilities hard. Use it when the probabilities themselves matter.
- **Brier score:** mean squared error of the probabilities. Measures accuracy and calibration together.

**Multi-class averaging.** `classification_report` shows three averages:

- **macro:** average over classes equally. Rare classes count as much as common ones.
- **weighted:** average weighted by class size. Close to accuracy.
- **micro:** pool all predictions. Equals accuracy for single-label problems.

Use **macro F1** when every class matters, even small ones.

**Regression metrics:** MAE (average absolute error, easy to explain), RMSE (punishes big errors more), R² (share of variance explained, 1 is perfect, 0 is "predict the mean").

## 5.2 Cross-validation

One test split is one noisy estimate. Cross-validation trains on k-1 folds and tests on the remaining fold, k times. You get a mean and a spread.

```python
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
res = cross_validate(clf, X_tr, y_tr, cv=cv, scoring=["f1", "roc_auc"])
print("f1      ", res["test_f1"].mean().round(3), "+/-", res["test_f1"].std().round(3))
print("roc_auc ", res["test_roc_auc"].mean().round(3))
```

Because `clf` is a Pipeline, preprocessing is refit inside every fold. No leakage.

If model A beats model B by less than the fold-to-fold spread, you have not shown that A is better.

## 5.3 Confidence intervals with the bootstrap

How sure is your test score? Resample the test set with replacement many times and look at the spread.

```python
y_arr = y_te.to_numpy()
rng = np.random.default_rng(0)
scores = []
for _ in range(1000):
    idx = rng.integers(0, len(y_arr), len(y_arr))
    scores.append(f1_score(y_arr[idx], pred[idx]))
lo, hi = np.percentile(scores, [2.5, 97.5])
print(f"F1 = {f1_score(y_te, pred):.3f}, 95% CI [{lo:.3f}, {hi:.3f}]")
```

## 5.4 Overfitting and learning curves

- **Train score high, validation score low:** overfitting. More data, more regularisation, a simpler model.
- **Both low:** underfitting. Better features, a stronger model, less regularisation.
- **Validation still rising as data grows:** more data will help.

```python
from sklearn.model_selection import learning_curve

sizes, tr_scores, va_scores = learning_curve(
    clf, X_tr, y_tr, cv=cv, scoring="f1",
    train_sizes=[0.1, 0.3, 0.6, 1.0],
)
for n, a, b in zip(sizes, tr_scores.mean(1), va_scores.mean(1)):
    print(f"n={n:<5} train f1 {a:.3f}   validation f1 {b:.3f}")
```

## 5.5 Error analysis

Metrics tell you how much. Error analysis tells you why. Pull the wrong predictions and read them.

```python
errors = X_te.assign(true=y_te, pred=pred, p=proba.round(2))
errors = errors[errors["true"] != errors["pred"]]
print(errors.sort_values("p").head(10))    # most confident mistakes are most useful
```

Look for patterns: one category, one value range, label errors in the data. Fixing data often beats switching models.

**Go deeper:** Zinkevich, "Rules of Machine Learning" (Google). Raschka, "Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning" (2018, free on arXiv).

# 6. Probabilities, calibration and thresholds

## 6.1 Calibration

A model is **calibrated** if, among all cases where it says 0.8, about 80% are positive. Many models are not.

- Logistic regression is usually close to calibrated.
- Random forests squash scores toward the middle.
- Boosting and modern neural networks are often **overconfident**.

You need calibration whenever you use the probability itself: setting thresholds, ranking by risk, combining models, deciding when to hand off to a human or a bigger model.

```python
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

rf = Pipeline([("prep", prep),
               ("model", RandomForestClassifier(n_estimators=300, random_state=0))])
rf.fit(X_tr, y_tr)
p_rf = rf.predict_proba(X_te)[:, 1]

frac_pos, mean_pred = calibration_curve(y_te, p_rf, n_bins=8)
for m, f in zip(mean_pred, frac_pos):
    print(f"model says {m:.2f}   reality {f:.2f}")
```

That table is a **reliability diagram** in text form. A perfect model has both columns equal.

**Expected Calibration Error (ECE)** sums the gaps, weighted by how many samples fall in each bin:

```python
def ece(y_true, p, n_bins=10):
    y_true = np.asarray(y_true)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p > lo) & (p <= hi)
        if m.any():
            total += abs(p[m].mean() - y_true[m].mean()) * m.mean()
    return total

print("ECE random forest:", round(ece(y_te, p_rf), 4))
```

**Fixing it:** `CalibratedClassifierCV` fits a small mapping from scores to probabilities on held-out folds.

- `method="sigmoid"` (Platt scaling): fits a logistic curve. Safe with little data.
- `method="isotonic"`: fits any increasing step function. More flexible, needs more data.

```python
cal = CalibratedClassifierCV(rf, method="isotonic", cv=5).fit(X_tr, y_tr)
p_cal = cal.predict_proba(X_te)[:, 1]
print("Brier before", round(brier_score_loss(y_te, p_rf), 4),
      " after", round(brier_score_loss(y_te, p_cal), 4))
print("ECE   before", round(ece(y_te, p_rf), 4),
      " after", round(ece(y_te, p_cal), 4))
```

**Temperature scaling** is the standard fix for neural networks. Divide the logits by one learned number `T` before the softmax. `T > 1` softens overconfident predictions. Accuracy does not change, because the ranking does not change. Fit `T` on a validation set:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
val_labels = torch.randint(0, 3, (500,))
val_logits = torch.randn(500, 3)
val_logits[torch.arange(500), val_labels] += 1.5   # somewhat right...
val_logits *= 4                                    # ...but overconfident

T = torch.ones(1, requires_grad=True)
opt = torch.optim.LBFGS([T], lr=0.1, max_iter=100)

def closure():
    opt.zero_grad()
    loss = F.cross_entropy(val_logits / T, val_labels)
    loss.backward()
    return loss

print("NLL before:", F.cross_entropy(val_logits, val_labels).item())
opt.step(closure)
print("learned T:", round(T.item(), 2))
print("NLL after: ", F.cross_entropy(val_logits / T, val_labels).item())
```

## 6.2 Decision thresholds

`predict()` uses a threshold of 0.5. That is almost never the best choice. Pick the threshold from what errors cost.

```python
from sklearn.metrics import precision_recall_curve

prec, rec, thr = precision_recall_curve(y_te, proba)
# Highest-recall threshold that still keeps precision >= 0.7
ok = prec[:-1] >= 0.7
t = thr[ok][0] if ok.any() else 0.5
print(f"threshold {t:.2f}: precision {prec[:-1][ok][0]:.2f}, recall {rec[:-1][ok][0]:.2f}")
```

**Cost-sensitive thresholds.** If a missed positive costs 10 and a false alarm costs 1, pick the threshold with the lowest total cost:

```python
COST_FN, COST_FP = 10, 1
best = min(
    (COST_FN * ((proba < t) & (y_te == 1)).sum() +
     COST_FP * ((proba >= t) & (y_te == 0)).sum(), t)
    for t in np.linspace(0.05, 0.95, 19)
)
print(f"lowest cost {best[0]} at threshold {best[1]:.2f}")
```

scikit-learn can tune the threshold with cross-validation for you: `TunedThresholdClassifierCV`.

## 6.3 Abstaining: selective prediction and cascades

Sometimes the best answer is "I'm not sure". A **selective classifier** only answers when confident and passes the rest on, to a human or a bigger, slower model. The trade-off is **coverage** (share answered) against **risk** (error rate on the answered part).

```python
conf = np.maximum(p_cal, 1 - p_cal)      # confidence of the predicted class
pred_cal = (p_cal >= 0.5).astype(int)
print(f"{'threshold':>9}{'coverage':>10}{'accuracy':>10}")
for t in [0.5, 0.7, 0.8, 0.9, 0.95]:
    m = conf >= t
    acc = (pred_cal[m] == y_te.to_numpy()[m]).mean()
    print(f"{t:>9.2f}{m.mean():>10.0%}{acc:>10.1%}")
```

This only works if probabilities are calibrated (6.1). A chain of models where each one defers the hard cases to the next is called a **cascade**. The same idea is used to save cost with large language models: send easy requests to a cheap model and hard ones to an expensive one.

**Go deeper:** Guo et al., "On Calibration of Modern Neural Networks" (2017). Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks" (2017). Chen et al., "FrugalGPT" (2023). Ong et al., "RouteLLM" (2024).

# 7. Hyperparameter tuning

Hyperparameters are settings you choose before training (`C`, `max_depth`, learning rate). Tune them with cross-validation on the training set, never on the test set.

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import loguniform

gb = Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(random_state=0))])

search = RandomizedSearchCV(
    gb,
    param_distributions={
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_depth": [3, 5, None],
        "model__max_iter": [100, 300],
    },
    n_iter=8, cv=cv, scoring="average_precision", random_state=0,
)
search.fit(X_tr, y_tr)
print(search.best_params_)
print("cv PR-AUC:", round(search.best_score_, 3))
print("test PR-AUC:", round(average_precision_score(y_te, search.predict_proba(X_te)[:, 1]), 3))
```

- **GridSearchCV:** tries every combination. Fine for 2 or 3 parameters.
- **RandomizedSearchCV:** samples combinations. Better for many parameters. Use `loguniform` for things like learning rate and `C` that span orders of magnitude.
- **Optuna:** smarter search that learns which regions look promising. The standard for serious tuning.

```python
# not run here: pip install optuna
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-3, 0.3, log=True)
    depth = trial.suggest_int("depth", 2, 8)
    model = Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(
        learning_rate=lr, max_depth=depth))])
    return cross_validate(model, X_tr, y_tr, cv=cv, scoring="f1")["test_score"].mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
print(study.best_params)
```

Tune the things that matter most first: regularisation strength and learning rate. Gains from tuning are usually smaller than gains from better data and features.

# 8. Deep learning with PyTorch

## 8.1 The five pieces

Every PyTorch project has the same five pieces:

1. **Tensors:** arrays that can live on a GPU and track gradients.
2. **Dataset and DataLoader:** serve data in shuffled mini-batches.
3. **Model** (`nn.Module`): layers in `__init__`, the math in `forward`.
4. **Loss:** one number for how wrong the model is.
5. **Optimizer:** updates the weights using the gradients.

```python
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Reuse the scikit-learn preprocessing. Neural nets need scaled numbers.
Xtr_t = torch.tensor(prep.fit_transform(X_tr), dtype=torch.float32)
Xte_t = torch.tensor(prep.transform(X_te), dtype=torch.float32)
ytr_t = torch.tensor(y_tr.to_numpy())
yte_t = torch.tensor(y_te.to_numpy())

# Hold out part of train for validation (early stopping below).
n_val = 300
train_ds = TensorDataset(Xtr_t[n_val:], ytr_t[n_val:])
Xva_t, yva_t = Xtr_t[:n_val], ytr_t[:n_val]
loader = DataLoader(train_ds, batch_size=64, shuffle=True)

class MLP(nn.Module):
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(n_hidden, n_out),
        )
    def forward(self, x):          # x: (batch, n_in)
        return self.net(x)         # logits: (batch, n_out). Not probabilities.

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MLP(Xtr_t.shape[1], 32, 2).to(device)
loss_fn = nn.CrossEntropyLoss()    # takes logits + integer labels, softmax inside
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
print(model)
```

## 8.2 The training loop

These lines appear in almost every PyTorch project. Learn to spot them.

```python
best_val, patience, bad_epochs = float("inf"), 5, 0
for epoch in range(100):
    model.train()                          # dropout ON
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)                 # 1. forward
        loss = loss_fn(logits, yb)         # 2. loss
        opt.zero_grad()                    # 3. clear old gradients
        loss.backward()                    # 4. compute gradients
        opt.step()                         # 5. update weights

    model.eval()                           # dropout OFF
    with torch.no_grad():                  # no gradients: faster, less memory
        val_loss = loss_fn(model(Xva_t.to(device)), yva_t.to(device)).item()

    if val_loss < best_val - 1e-4:         # early stopping
        best_val, bad_epochs = val_loss, 0
        torch.save(model.state_dict(), "best_mlp.pt")
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            print(f"stopped at epoch {epoch}, best val loss {best_val:.4f}")
            break

model.load_state_dict(torch.load("best_mlp.pt"))
model.eval()
with torch.no_grad():
    probs = torch.softmax(model(Xte_t.to(device)), dim=1)[:, 1].cpu().numpy()
print("test PR-AUC:", round(average_precision_score(y_te, probs), 3))
```

**Common bugs to look for when reading PyTorch code:**

- Forgetting `model.eval()`: dropout stays on at test time.
- Forgetting `opt.zero_grad()`: gradients add up across batches.
- Applying softmax before `CrossEntropyLoss`: it already does that.
- Tensors on different devices: "expected all tensors to be on the same device".
- Wrong label dtype: `CrossEntropyLoss` wants integer class ids (`int64`).

## 8.3 The same thing in Keras

Same ideas, different names. `compile` sets loss and optimizer. `fit` runs the loop.

```python
# not run here: pip install tensorflow
import keras

model = keras.Sequential([
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(2),
])
model.compile(optimizer="adamw",
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
model.fit(X_train, y_train, validation_split=0.2, epochs=100,
          callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
```

**Go deeper:** PyTorch "Learn the Basics" tutorial. Karpathy, "Neural Networks: Zero to Hero" (YouTube).

# 9. Text with pretrained transformers

## 9.1 Tokenizer + model

```python
from transformers import AutoModelForSequenceClassification

name = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
clf_tf = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)

batch = tok(["I loved this film", "Terrible, would not watch again"],
            padding=True, return_tensors="pt")
with torch.no_grad():
    out = clf_tf(**batch)                 # ** passes input_ids and attention_mask
print(out.logits.shape)                   # (2, 2): one score per class per text
```

The model is a pretrained encoder with a new, randomly initialised linear **classification head** on top. That is why the predictions above are random. Fine-tuning trains the head and adjusts the encoder for your task.

- **Encoder** models (BERT, DistilBERT, ModernBERT) read the whole text in both directions. Good for classification and embeddings.
- **Decoder** models (GPT, Llama, Qwen) predict the next token. Good for generation.

## 9.2 Fine-tuning with Trainer

```python
# not run here: downloads data, slow on CPU. pip install datasets accelerate
from datasets import load_dataset
from transformers import Trainer, TrainingArguments

ds = load_dataset("imdb")
ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=256), batched=True)

args = TrainingArguments(
    output_dir="out",
    learning_rate=2e-5,            # small: we are adjusting, not learning from zero
    per_device_train_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    eval_strategy="epoch",
)
trainer = Trainer(model=clf_tf, args=args, processing_class=tok,
                  train_dataset=ds["train"], eval_dataset=ds["test"])
trainer.train()
trainer.save_model("my-classifier")
```

`Trainer` runs the same loop as chapter 8, plus batching, evaluation, checkpoints and mixed precision.

## 9.3 Embeddings: text as vectors

An embedding model turns each text into one vector. Similar meanings get nearby vectors. Then any scikit-learn model can sit on top.

```python
# not run here: pip install sentence-transformers
from sentence_transformers import SentenceTransformer

emb = SentenceTransformer("all-MiniLM-L6-v2")
E = emb.encode(["a cat on a mat", "a kitten on a rug", "stock prices fell"])
print(E.shape)                  # (3, 384)
LogisticRegression().fit(E_train, y_train)   # a strong, cheap text classifier
```

**SetFit** builds on this: it fine-tunes the embedding model on as few as 8 examples per class.

**Go deeper:** Stanford CS224N (YouTube). Tunstall et al., *Natural Language Processing with Transformers*. Hugging Face LLM course, chapters 1 to 3.

# 10. Understanding the model

```python
lr_pipe = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000))]).fit(X_tr, y_tr)
names = lr_pipe.named_steps["prep"].get_feature_names_out()
coefs = lr_pipe.named_steps["model"].coef_[0]
for n, c in sorted(zip(names, coefs), key=lambda p: -abs(p[1]))[:5]:
    print(f"{n:<20} {c:+.3f}")   # sign = direction, size = strength (scaled features)
```

**Permutation importance** works for any model: shuffle one column and see how much the score drops.

```python
from sklearn.inspection import permutation_importance

r = permutation_importance(rf, X_te, y_te, scoring="average_precision",
                           n_repeats=10, random_state=0)
for col, m in sorted(zip(X_te.columns, r.importances_mean), key=lambda p: -p[1]):
    print(f"{col:<8} {m:.4f}")
```

- `feature_importances_` on tree models is fast but biased toward high-cardinality features. Prefer permutation importance.
- **SHAP** explains individual predictions: how much each feature pushed this one prediction up or down.

```python
# not run here: pip install shap
import shap
explainer = shap.Explainer(model_fn, background_data)
shap.plots.waterfall(explainer(one_row)[0])
```

**Go deeper:** Molnar, *Interpretable Machine Learning* (free online).

# 11. Saving, exporting and serving small models

## 11.1 Saving

```python
import joblib

joblib.dump(lr_pipe, "model.joblib")          # whole scikit-learn pipeline
loaded = joblib.load("model.joblib")
print(loaded.predict(X_te[:3]))

torch.save(model.state_dict(), "mlp.pt")      # PyTorch: save weights, not the object
m2 = MLP(Xtr_t.shape[1], 32, 2)
m2.load_state_dict(torch.load("mlp.pt"))
```

Pickled files (joblib, `torch.save` objects) can run code when loaded. Only load files you trust. Hugging Face uses `safetensors` for this reason.

## 11.2 ONNX: one file, runs anywhere

ONNX stores the computation graph plus weights. `onnxruntime` runs it fast from Python, C++, Go, Java and more, without PyTorch installed.

```python
import onnxruntime as ort

model.cpu().eval()
torch.onnx.export(
    model, (Xte_t[:1],), "mlp.onnx",
    input_names=["x"], output_names=["logits"],
    dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},   # any batch size
    dynamo=False,
)
sess = ort.InferenceSession("mlp.onnx", providers=["CPUExecutionProvider"])
(onnx_logits,) = sess.run(None, {"x": Xte_t[:5].numpy()})
with torch.no_grad():
    torch_logits = model(Xte_t[:5]).numpy()
print("max diff vs PyTorch:", float(np.abs(onnx_logits - torch_logits).max()))
```

Always check the exported model gives the same outputs as the original.

## 11.3 Making models smaller and faster

- **Quantisation:** store weights in 8-bit integers or FP8 instead of 32-bit floats. About 4x smaller, often faster, small accuracy loss.
- **Distillation:** train a small "student" model to copy a big "teacher". DistilBERT is BERT distilled.
- **Pruning:** remove weights that matter little.
- **Batching:** process many requests together. GPUs are much more efficient on batches.

# 12. Serving large language models

## 12.1 vLLM

```python
# not run here: needs a Linux GPU. pip install vllm
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    gpu_memory_utilization=0.85,   # share of GPU memory for weights + KV cache
    max_model_len=4096,            # max prompt + output tokens
    tensor_parallel_size=1,        # split the model across this many GPUs
)
params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=256)
outs = llm.generate(["What is Kubernetes?", "Write a haiku about GPUs."], params)
for o in outs:
    print(o.outputs[0].text)

# As a server with an OpenAI-compatible API:
#   vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 4096
# Then any OpenAI client works with base_url="http://localhost:8000/v1".
```

## 12.2 The ideas behind it

**Generation has two phases:**

- **Prefill:** process the whole prompt at once. Many tokens in parallel. Limited by compute.
- **Decode:** produce one token at a time. Each step reads all the weights from memory for one token per sequence. Limited by memory bandwidth.

**KV cache.** At every step, attention needs the keys and values of all earlier tokens. Storing them instead of recomputing them is the KV cache. It is often the biggest user of GPU memory. You can compute its size:

```python
layers, kv_heads, head_dim, bytes_per = 32, 8, 128, 2    # an 8B model in FP16
per_token = 2 * layers * kv_heads * head_dim * bytes_per  # 2 = keys + values
print(per_token / 1024, "KiB per token")                  # 128 KiB
print(per_token * 8192 / 2**30, "GiB for one 8k-token sequence")   # 1 GiB
```

**Why decode is memory-bound.** For each token, the GPU reads every weight once. So for a single sequence, the upper limit is roughly memory bandwidth / model size:

```python
model_bytes = 8e9 * 2          # 8B parameters in FP16
bandwidth = 3.35e12            # H100 memory bandwidth in bytes/s
print(round(bandwidth / model_bytes), "tokens/s upper bound at batch size 1")
```

Batching many sequences shares that one weight read across all of them. That is why batching raises throughput so much.

**Key terms:**

- **PagedAttention:** stores the KV cache in small pages, like an OS stores memory. No wasted space, so more sequences fit. The core idea of vLLM.
- **Continuous batching:** finished sequences leave the batch and new ones join at every step. No waiting for the slowest request.
- **Prefix caching:** reuse the KV cache when many requests share the same start (a system prompt).
- **Speculative decoding:** a small model drafts several tokens and the big model checks them in one pass. Same output, faster.
- **Quantisation** (FP8, INT4, AWQ, GPTQ): smaller weights mean less memory to read per token, so decode gets faster.
- **Tensor parallelism:** split each layer across GPUs when the model does not fit on one.
- **Metrics:** TTFT (time to first token, set by prefill and queueing), TPOT or ITL (time per output token, set by decode), throughput (tokens/s across all users), and goodput (requests that met the latency target).

**Go deeper:** Kwon et al., "Efficient Memory Management for LLM Serving with PagedAttention" (vLLM, 2023). Zheng et al., "SGLang" (2024). Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (2023). Dao et al., FlashAttention papers. Horace He, "Making Deep Learning Go Brrrr From First Principles". Google DeepMind, "How to Scale Your Model". Huyen, *AI Engineering*.

# 13. Tracking experiments

Write down every run: parameters, metrics, the model file. Otherwise you cannot tell which change helped.

```python
# not run here: pip install mlflow
import mlflow

with mlflow.start_run():
    mlflow.log_params({"model": "logreg", "C": 1.0})
    mlflow.log_metric("pr_auc", 0.71)
    mlflow.sklearn.log_model(lr_pipe, "model")
# Then: mlflow ui   and open http://localhost:5000
```

# 14. Cheat sheets

## Which preprocessing for which model

- **Linear models, SVM, kNN, neural nets:** impute + scale numeric, one-hot categorical.
- **Trees and boosting:** no scaling. Ordinal or native categorical. Boosting handles NaN itself.
- **Text, classic:** TF-IDF with word 1-2 grams, `sublinear_tf=True`, `min_df=2`. Try char n-grams for messy text.
- **Text, neural:** the model's own tokenizer. Never mix tokenizers between training and serving.

## Which metric

- **Balanced classes, all errors equal:** accuracy, macro F1.
- **Imbalanced, positives matter:** PR-AUC, recall at a fixed precision, F1.
- **You use the probabilities:** log loss, Brier score, ECE.
- **Ranking:** ROC-AUC.
- **Errors have known costs:** total expected cost at the chosen threshold.
- **Regression:** MAE to explain, RMSE when big errors hurt more.

## Debugging a bad model, in order

1. Check the data: shapes, label balance, missing values, duplicates between train and test.
2. Run a dummy baseline and a logistic regression baseline.
3. Check for leakage: suspiciously high scores are a red flag.
4. Look at the errors (5.5).
5. Learning curve: overfitting or underfitting? (5.4)
6. Only then try bigger models or tuning.

## Map: reading list to chapters

- **Wang & Manning, "Baselines and Bigrams":** chapters 3.6 and 4.2.
- **Joulin et al., "Bag of Tricks" (fastText):** 3.6, 4.2.
- **Grinsztajn et al. 2022, trees vs deep learning:** 4.2.
- **Kuhn & Johnson, *Feature Engineering and Selection*:** chapter 3.
- **Kuhn & Johnson, *Applied Predictive Modeling*:** chapters 4, 5, 7.
- **Raschka, *Machine Learning with PyTorch and Scikit-Learn*:** chapters 3 to 8.
- **Géron, *Hands-On Machine Learning*:** the whole pipeline, chapters 1 to 9.
- **Guo et al. 2017, calibration:** 6.1.
- **Selective classification / learning to defer:** 6.3.
- **FrugalGPT, RouteLLM, Hybrid LLM:** 6.3.
- **Zinkevich, "Rules of ML":** 5.5, 14.
- **Molnar, *Interpretable ML*:** chapter 10.
- **Jurafsky & Martin, *Speech and Language Processing*:** 3.6, 9.
- **Stanford CS224N, Tunstall et al., Hugging Face course:** chapter 9.
- **Karpathy "Zero to Hero", Raschka *Build an LLM from Scratch*:** chapters 8, 9.
- **vLLM, SGLang, FlashAttention, speculative decoding papers:** chapter 12.
- **Horace He, "How to Scale Your Model", *Inference Engineering*:** chapter 12.
- **Huyen, *Designing ML Systems* and *AI Engineering*:** chapters 11 to 13.
