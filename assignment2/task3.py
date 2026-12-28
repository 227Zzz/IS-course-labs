"""Task 3.1: zero-shot baselines and follow-up checks on validation emails."""

from html import unescape
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import pipeline

from task1 import SEED
from task2 import validation_scores

MODEL = "typeform/mobilebert-uncased-mnli"
REVISION = "7bde1575aeaec3819a2ed901a35f114faf4a5318"
CHECKPOINTS = {
    "MobileBERT": (MODEL, REVISION),
    "BART": ("facebook/bart-large-mnli", "d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"),
}
TEMPLATE = "This is {}."
# Each pair is ordered phishing, legitimate. The pipeline sorts results by score.
LABEL_SETS = {
    "Short": ["a phishing email", "a legitimate email"],
    "Descriptive": [
        "a fraudulent email intended to deceive the recipient",
        "a genuine email from a legitimate sender",
    ],
}
BROAD = ["a spam, scam or phishing email", "a legitimate personal or business email"]


def sample_test(test, n=500):
    """Sort by original ID so the sample survives a change in row order."""
    return test.sort_index().sample(n=n, random_state=SEED, replace=False)


def load_classifier(model_name):
    model, revision = CHECKPOINTS[model_name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_name == "BART" and device == "cpu" and torch.backends.mps.is_available():
        device = "mps"
    classifier = pipeline(
        "zero-shot-classification", model=model, revision=revision, device=device,
        dtype=torch.float16 if device == "mps" else torch.float32,
    )
    label_ids = {k.lower(): v for k, v in classifier.model.config.label2id.items()}
    assert classifier.entailment_id == label_ids["entailment"]
    classifier.tokenizer.model_max_length = 512
    return classifier


def prepare_inputs(texts, tokenizer, *, include_tail=False):
    """Use one body budget for every label pair within a model."""
    pairs = [*LABEL_SETS.values(), BROAD]
    hypotheses = [TEMPLATE.format(label) for pair in pairs for label in pair]
    lengths = tokenizer(hypotheses, add_special_tokens=False)["input_ids"]
    budget = 512 - tokenizer.num_special_tokens_to_add(pair=True) - max(map(len, lengths))
    encoded = tokenizer(
        texts.tolist(), add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )
    clipped = pd.Series([len(ids) > budget for ids in encoded["input_ids"]], index=texts.index)

    def trim(text, limit, from_end=False):
        # A partial word can split into more tokens when the pipeline tokenizes it again.
        while len(tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]) > limit:
            text = text[1:] if from_end else text[:-1]
        return text

    selected = texts.copy()
    for i, offsets in zip(texts.index, encoded["offset_mapping"]):
        if not clipped.at[i]:
            continue
        text = texts.at[i]
        n = budget // 2 if include_tail else budget
        selected.at[i] = trim(text[:offsets[n - 1][1]], n)
        if include_tail:
            tail = text[offsets[-(budget - n)][0]:]
            selected.at[i] += "\n" + trim(tail, budget - n, from_end=True)
    return selected, budget, clipped


def predict_labels(classifier, texts, labels, batch_size):
    """Sort similar lengths into batches and return predictions by original email ID."""
    if texts.empty:
        return pd.Series(index=texts.index, dtype=int)
    if classifier.model.config.model_type == "bart":
        lengths = classifier.tokenizer(texts.tolist(), add_special_tokens=False)["input_ids"]
        order = pd.Series(list(map(len, lengths)), index=texts.index).sort_values(kind="stable")
    else:
        order = texts.str.len().sort_values()
    ordered = texts.loc[order.index]
    outputs = classifier(
        ordered.tolist(), candidate_labels=labels, hypothesis_template=TEMPLATE,
        multi_label=False, batch_size=batch_size, num_workers=0,
    )
    if len(outputs) != len(ordered) or any(
        out["sequence"] != text or not np.isfinite(out["scores"]).all()
        for text, out in zip(ordered, outputs)
    ):
        raise ValueError("Check pipeline output order, count and scores.")
    values = [int(out["labels"][0] == labels[0]) for out in outputs]
    return pd.Series(values, index=ordered.index).reindex(texts.index)


def scores(y, pred):
    return {
        **validation_scores(y, pred),
        "FP": int(((y == 0) & (pred == 1)).sum()),
        "FN": int(((y == 1) & (pred == 0)).sum()),
    }


def run_zero_shot(sample, batch_size=8, *, model_name="MobileBERT"):
    classifier = load_classifier(model_name)
    texts, budget, clipped = prepare_inputs(sample["raw_text"], classifier.tokenizer)
    predictions = sample[["label"]].copy()
    rows = []
    for name, labels in LABEL_SETS.items():
        start = perf_counter()
        predictions[name] = predict_labels(classifier, texts, labels, batch_size)
        seconds = perf_counter() - start
        rows.append({
            "Labels": name,
            **scores(sample["label"], predictions[name]),
            "Inference (s)": seconds,
        })
    info = {
        "device": classifier.device.type, "body_tokens": budget,
        "truncated": int(clipped.sum()), "cut": clipped,
    }
    return pd.DataFrame(rows).set_index("Labels"), predictions, info


def error_summary(sample, mobile, bart, mobile_cut, bart_cut):
    """Count shared misses, then check recall on full and truncated phishing emails."""
    phishing = sample["label"].eq(1)
    missed = phishing & mobile["Short"].eq(0) & bart["Short"].eq(0)
    all_missed = missed & mobile["Descriptive"].eq(0) & bart["Descriptive"].eq(0)
    text = sample["raw_text"].map(unescape).str.replace(r"\s+", " ", regex=True)
    sales = text.str.contains(
        r"\b(?:price|prices|discount|order now|buy now|sale|cheap|free shipping|"
        r"save up to|special offer|limited time offer)\b", case=False
    )
    print(f"Shared misses with short labels: {missed.sum()} of {phishing.sum()} phishing emails")
    print(f"Sales terms in shared misses: {(missed & sales).sum()} of {missed.sum()}")
    print(f"Missed in all four runs: {all_missed.sum()}")
    rows = []
    for name, pred, cut in [("MobileBERT", mobile, mobile_cut), ("BART", bart, bart_cut)]:
        row = {"Model": name}
        for group, mask in [("Full", ~cut), ("Truncated", cut)]:
            found = pred.loc[phishing & mask, "Short"]
            row[group] = f"{found.sum()}/{len(found)} ({found.mean():.1%})"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")


def run_followup(sample, batch_size=8):
    """Compare wording and truncation on a separate validation sample."""
    classifier = load_classifier("MobileBERT")
    prefix, _, cut = prepare_inputs(sample["raw_text"], classifier.tokenizer)
    ends, _, _ = prepare_inputs(sample.loc[cut, "raw_text"], classifier.tokenizer, include_tail=True)
    predictions = sample[["label"]].copy()
    predictions["cut"] = cut
    for name, labels in [("Short", LABEL_SETS["Short"]), ("Broad", BROAD)]:
        first = predict_labels(classifier, prefix, labels, batch_size)
        # Reuse predictions for the emails that fit in full.
        both = first.copy()
        both.loc[cut] = predict_labels(classifier, ends, labels, batch_size)
        predictions[name + "_prefix"] = first
        predictions[name + "_ends"] = both
    return predictions


def followup_scores(predictions):
    y = predictions["label"]
    long_phishing = predictions["cut"] & y.eq(1)
    rows = []
    for name in ["Short", "Broad"]:
        for method in ["prefix", "ends"]:
            pred = predictions[name + "_" + method]
            rows.append({
                "Labels": name, "Input": method,
                **scores(y, pred),
                "Long phishing caught": f"{pred[long_phishing].sum()}/{long_phishing.sum()}",
            })
    return pd.DataFrame(rows).set_index(["Labels", "Input"])

