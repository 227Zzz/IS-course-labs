"""Task 2: compare text representations on the fixed validation split."""

from time import perf_counter

import gensim.downloader as api
import matplotlib.pyplot as plt
import numpy as np
from gensim.models import Word2Vec
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from task1 import SEED


def validation_scores(y_true, y_pred):
    """Report precision, recall and F1 for phishing (label 1)."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def run_tfidf(train, validation):
    """Fit six independent pipelines and keep them for later comparison."""
    versions = {"Removed": "clean_removed", "Marked": "clean_token"}
    models = {}
    rows = []

    for treatment, column in versions.items():
        classifiers = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
            "Linear SVM": LinearSVC(random_state=SEED),
            "Multinomial NB": MultinomialNB(),
        }
        for name, classifier in classifiers.items():
            # Task 1 already lowercased and separated the tokens with spaces.
            model = Pipeline([
                ("tfidf", TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)),
                ("classifier", classifier),
            ])

            start = perf_counter()
            model.fit(train[column], train["label"])
            fit_seconds = perf_counter() - start

            predictions = model.predict(validation[column])
            models[treatment, name] = model
            rows.append({
                "URLs": treatment,
                "Classifier": name,
                **validation_scores(validation["label"], predictions),
                "Fit (s)": fit_seconds,
            })

    results = pd.DataFrame(rows).sort_values("F1", ascending=False, ignore_index=True)
    return results, models


def mean_vectors(documents, vectors):
    """Average known word occurrences. Leave an all-zero row if none are known."""
    features = np.zeros((len(documents), vectors.vector_size), dtype=np.float32)
    empty = 0
    for i, words in enumerate(documents):
        known = [word for word in words if word in vectors]
        if known:
            features[i] = vectors[known].mean(axis=0)
        else:
            empty += 1
    return features, empty


def run_embeddings(train, validation):
    """Compare two in-domain Word2Vec models and pretrained English GloVe."""
    train_words = train["clean_removed"].str.split()
    val_words = validation["clean_removed"].str.split()
    rows, embeddings, classifiers = [], {}, {}

    for name in ["CBOW", "Skip-gram", "GloVe"]:
        if name == "GloVe":
            vectors = api.load("glove-wiki-gigaword-100")
            start = perf_counter()
        else:
            start = perf_counter()
            word2vec = Word2Vec(
                sentences=train_words, vector_size=100, window=5, min_count=5,
                sg=int(name == "Skip-gram"), epochs=5, seed=SEED, workers=1,
            )
            vectors = word2vec.wv

        x_train, empty_train = mean_vectors(train_words, vectors)
        model = LogisticRegression(max_iter=1000, random_state=SEED)
        model.fit(x_train, train["label"])
        fit_seconds = perf_counter() - start

        x_val, empty_val = mean_vectors(val_words, vectors)
        predictions = model.predict(x_val)
        rows.append({
            "Representation": name,
            "Vocabulary": len(vectors),
            "Empty train": empty_train,
            "Empty val": empty_val,
            **validation_scores(validation["label"], predictions),
            "Fit (s)": fit_seconds,
        })
        embeddings[name] = vectors
        classifiers[name] = model
    return pd.DataFrame(rows), embeddings, classifiers


def nearest_words(embeddings, queries, topn=5):
    """List neighbours in each model's full vocabulary by cosine similarity."""
    rows = []
    for query in queries:
        for name, vectors in embeddings.items():
            neighbours = vectors.most_similar(query, topn=topn)
            row = {"Query": query, "Embedding": name}
            for rank, (word, score) in enumerate(neighbours, start=1):
                row[rank] = f"{word} ({score:.2f})"
            rows.append(row)
    return pd.DataFrame(rows).set_index(["Query", "Embedding"])


def tune_tfidf(train, validation, tfidf_models):
    """Select settings by training-fold phishing F1 and refit on all training rows."""
    x = train["clean_removed"]
    y = train["label"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(x, y, groups=x))
    for fit_ids, held_ids in folds:
        assert set(x.iloc[fit_ids]).isdisjoint(x.iloc[held_ids])

    grid = {
        "classifier__class_weight": [None, "balanced"],
        "tfidf__sublinear_tf": [False, True],
    }
    models, scores, finalists = {}, [], []
    for name in ["Linear SVM", "Logistic Regression"]:
        baseline = tfidf_models["Removed", name]
        # Recent sklearn versions use alpha = 1/C for Logistic Regression.
        use_alpha = name == "Logistic Regression" and "alpha" in baseline["classifier"].get_params()
        strength = "classifier__alpha" if use_alpha else "classifier__C"
        params_grid = {**grid, strength: [0.1, 1.0, 10.0]}
        search = GridSearchCV(baseline, params_grid, scoring="f1", cv=folds, error_score="raise")
        search.fit(x, y)
        models[name] = search.best_estimator_
        results = search.cv_results_
        for i, params in enumerate(results["params"]):
            row = {
                "Classifier": name,
                "C": 1 / params[strength] if use_alpha else params[strength],
                "Weights": params["classifier__class_weight"] or "uniform",
                "TF": "log" if params["tfidf__sublinear_tf"] else "raw",
                "CV F1": results["mean_test_score"][i],
                "CV SD": results["std_test_score"][i],
            }
            scores.append(row)
            if i == search.best_index_:
                best = row
        predictions = search.predict(validation["clean_removed"])
        finalists.append({
            **best,
            **validation_scores(validation["label"], predictions),
            "Fit (s)": search.refit_time_,
        })

    comparison = pd.DataFrame(finalists).sort_values("F1", ascending=False, ignore_index=True)
    return pd.DataFrame(scores), comparison, models


def plot_word_pca(embeddings):
    """Fit PCA separately in each vector space using the same selected words."""
    groups = {
        "Credentials": ["password", "account", "verify", "login"],
        "Money": ["bank", "money", "payment", "credit"],
        "Work": ["meeting", "project", "team", "office"],
    }
    words = sum(groups.values(), [])
    colors = ["#93482b", "#14665f", "#404897"]
    # Move labels apart where neighbouring words project onto the same spot.
    offsets = {
        "CBOW": {"meeting": (4, 6), "project": (-38, -12), "bank": (4, 4),
                 "payment": (-28, 12), "credit": (-30, -10),
                 "money": (3, -13), "login": (3, -13)},
        "Skip-gram": {"meeting": (-39, 5), "project": (4, -10),
                      "bank": (3, -13), "credit": (-30, -10), "password": (-5, -14), "verify": (-28, 5)},
        "GloVe": {"credit": (-35, 3), "payment": (3, -13), "meeting": (-42, 3)},
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    for ax, (name, vectors) in zip(axes, embeddings.items()):
        matrix = vectors[words]
        unit_vectors = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        pca = PCA(n_components=2)
        points = pca.fit_transform(unit_vectors)
        for (group, terms), color in zip(groups.items(), colors):
            xy = points[[words.index(word) for word in terms]]
            ax.scatter(*xy.T, color=color, label=group, s=35)
            for word, point in zip(terms, xy):
                offset = offsets[name].get(word, (4, 4))
                ax.annotate(word, point, xytext=offset, textcoords="offset points",
                            fontsize=9, color=color)
        ax.set_title(f"{name} ({pca.explained_variance_ratio_.sum():.0%} variance)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.margins(x=0.25, y=0.18)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=8)
    plt.show()
