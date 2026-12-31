"""Part C: ticket text cleaning and classification.

Run from the project folder: python src/text.py
"""
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS, CountVectorizer,
                                             TfidfVectorizer)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

EMBED_NAME = "all-MiniLM-L6-v2"
STEMMER = PorterStemmer()


def clean_text(s):
    """Lowercase, remove links, mentions, order references, hashtags,
    punctuation and digits, then split into words."""
    s = str(s).lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"(\border\s*)?#?\bord\d+\b", " ", s)
    s = re.sub(r"#\w+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return s.split()


def preprocess(s):
    """clean_text, then remove stop words and apply Porter stemming."""
    return [STEMMER.stem(w) for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]


def tfidf_manual(corpus, doc_index, term):
    """TF = count / total terms in the document. IDF = log(N / documents with term)."""
    docs = [d.split() if isinstance(d, str) else d for d in corpus]
    doc = docs[doc_index]
    containing = sum(term in d for d in docs)
    if not doc or containing == 0:
        return 0.0
    return doc.count(term) / len(doc) * math.log(len(docs) / containing)


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_NAME)


def embed(texts):
    """Sentence embeddings of lightly cleaned (not stemmed) text."""
    vectors = _embedder().encode([" ".join(clean_text(t)) for t in texts])
    assert vectors.shape[1] == 384
    return np.asarray(vectors, dtype="float32")


def _network(n_classes):
    from torch import nn
    return nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(128, n_classes))


def classify_ticket(text):
    """Return (category, confidence) using the chosen classifier."""
    choice = json.loads(Path("models/ticket_choice.json").read_text())
    if choice["model"] == "tfidf":
        model = joblib.load("models/ticket_tfidf_v1.pkl")
        proba = model.predict_proba([" ".join(preprocess(text))])[0]
        classes = model.classes_
    else:
        import torch
        classes = choice["classes"]
        net = _network(len(classes))
        net.load_state_dict(torch.load("models/ticket_mlp_v1.pt"))
        net.eval()
        with torch.no_grad():
            proba = torch.softmax(net(torch.from_numpy(embed([text]))), dim=1)[0].numpy()
    best = int(np.argmax(proba))
    return str(classes[best]), float(proba[best])


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows] + [""]


def _evaluate(name, y_true, y_pred, classes):
    rep = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    rows = [[c, f"{rep[c]['precision']:.4f}", f"{rep[c]['recall']:.4f}",
             f"{rep[c]['f1-score']:.4f}"] for c in classes]
    macro = f1_score(y_true, y_pred, labels=classes, average="macro")
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    lines = [f"## {name}", ""] + _table(["Category", "Precision", "Recall", "F1"], rows)
    lines += [f"Macro-F1: {macro:.4f}", ""]
    lines += _table(["True \\ Predicted"] + classes,
                    [[c] + list(row) for c, row in zip(classes, matrix)])
    return lines, macro, {c: rep[c]["f1-score"] for c in classes}


def _columns(df):
    """Find the category column (6 values) and the ticket text column (longest text)."""
    label = next(c for c in df.columns if df[c].nunique() == 6)
    texts = [c for c in df.columns if c != label and not pd.api.types.is_numeric_dtype(df[c])]
    return max(texts, key=lambda c: df[c].astype(str).str.len().mean()), label


def main():
    import torch
    from torch import nn
    import nltk
    from nltk.stem import WordNetLemmatizer

    df = pd.read_csv("data/raw/tickets.csv")
    text_col, label_col = _columns(df)
    print("Text column:", text_col, "| Category column:", label_col)
    texts = df[text_col].astype(str).tolist()
    labels = df[label_col].astype(str).tolist()
    classes = sorted(set(labels))
    tokens = [preprocess(t) for t in texts]
    docs = [" ".join(t) for t in tokens]
    Path("models").mkdir(exist_ok=True)
    out = ["# Ticket text report", "", "## Cleaning", ""]
    out += _table(["Original", "Cleaned"],
                  [[t.replace("|", "/"), " ".join(clean_text(t))] for t in texts[:5]])

    nltk.download("wordnet", quiet=True)
    lemmatizer = WordNetLemmatizer()
    vocab = Counter(w for t in texts for w in clean_text(t) if w not in ENGLISH_STOP_WORDS)
    differ = [(w, STEMMER.stem(w), lemmatizer.lemmatize(w, "v")) for w, _ in vocab.most_common()]
    differ = [d for d in differ if d[1] != d[2]][:3]
    out += ["Chosen technique: Porter stemming.", ""]
    out += _table(["Word", "Stem (chosen)", "Lemma"], differ)

    out += ["## Bag of Words and TF-IDF", ""]
    rows = []
    for name, vec in [("Bag of Words", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
        m = vec.fit_transform(docs)
        zero = 100 * (1 - m.nnz / (m.shape[0] * m.shape[1]))
        rows.append([name, len(vec.vocabulary_), f"{m.shape[0]} x {m.shape[1]}", f"{zero:.2f}"])
    out += _table(["Matrix", "Vocabulary", "Shape", "Zero cells (%)"], rows)

    i = next((n for n, t in enumerate(tokens) if "refund" in t), 0)
    term = "refund" if "refund" in tokens[i] else tokens[i][0]
    count, total = tokens[i].count(term), len(tokens[i])
    containing = sum(term in t for t in tokens)
    tf, idf = count / total, math.log(len(tokens) / containing)
    out += [f"Ticket {i}: \"{texts[i]}\", term \"{term}\".", "",
            f"- TF = {count} / {total} = {tf:.6f}",
            f"- IDF = ln({len(tokens)} / {containing}) = {idf:.6f}",
            f"- TF-IDF = {tf:.6f} x {idf:.6f} = {tf * idf:.6f}",
            f"- tfidf_manual returns {tfidf_manual(tokens, i, term):.6f}", ""]
    scores = sorted(((tfidf_manual(tokens, i, w), w) for w in set(tokens[i])), reverse=True)[:5]
    out += _table(["Top term", "Score"], [[w, f"{s:.4f}"] for s, w in scores])

    out += ["## Class balance", ""]
    out += _table(["Category", "Tickets"], sorted(Counter(labels).items()))

    train, test = train_test_split(range(len(texts)), test_size=0.2,
                                   stratify=labels, random_state=42)
    y_train = [labels[n] for n in train]
    y_test = [labels[n] for n in test]

    pipe = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=2000, random_state=42))
    pipe.fit([docs[n] for n in train], y_train)
    pred1 = pipe.predict([docs[n] for n in test])
    joblib.dump(pipe, "models/ticket_tfidf_v1.pkl")
    lines, macro1, f1_a = _evaluate("Classifier 1: TF-IDF + logistic regression",
                                    y_test, pred1, classes)
    out += lines

    torch.manual_seed(42)
    X = torch.from_numpy(embed(texts))
    X_train, X_test = X[list(train)], X[list(test)]
    t_train = torch.tensor([classes.index(c) for c in y_train])
    net = _network(len(classes))
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(net.parameters(), lr=0.001)
    losses = []
    net.train()
    for epoch in range(1, 151):
        optimiser.zero_grad()
        logits = net(X_train)
        loss = loss_fn(logits, t_train)
        loss.backward()
        optimiser.step()
        if epoch % 10 == 0:
            losses.append([epoch, f"{loss.item():.4f}"])
    net.eval()
    with torch.no_grad():
        pred2 = [classes[n] for n in net(X_test).argmax(1).tolist()]
        train_pred = [classes[n] for n in net(X_train).argmax(1).tolist()]
    torch.save(net.state_dict(), "models/ticket_mlp_v1.pt")
    lines, macro2, f1_b = _evaluate("Classifier 2: embeddings + PyTorch network",
                                    y_test, pred2, classes)
    out += lines
    out += ["Setup: two linear layers with ReLU, dropout 0.3 (limits overfitting on a small "
            "data set), Adam with learning rate 0.001, 150 epochs.", ""]
    out += _table(["Epoch", "Training loss"], losses)
    train_macro = f1_score(y_train, train_pred, average="macro")
    out += [f"Train macro-F1: {train_macro:.4f}. Test macro-F1: {macro2:.4f}.", ""]

    out += ["## Comparison", ""]
    rows = [[c, f"{f1_a[c]:.4f}", f"{f1_b[c]:.4f}"] for c in classes]
    rows.append(["Macro-F1", f"{macro1:.4f}", f"{macro2:.4f}"])
    out += _table(["Category", "TF-IDF + LR", "Embeddings + network"], rows)

    chosen = "tfidf" if macro1 >= macro2 else "mlp"
    runs = [("TF-IDF + LR", pred1), ("Embeddings + network", pred2)]
    if chosen == "mlp":
        runs.reverse()
    errors, seen = [], set()
    for name, pred in runs:
        for n, p in zip(test, pred):
            if p != labels[n] and texts[n] not in seen and len(errors) < 5:
                seen.add(texts[n])
                errors.append([name, texts[n].replace("|", "/"), labels[n], p])
    out += ["## Error analysis", ""]
    out += _table(["Classifier", "Ticket", "True", "Predicted"], errors)
    out += [f"Distinct wrong tickets listed: {len(errors)}.", "",
            f"**Chosen for routing: {runs[0][0]}** (higher test macro-F1; this choice "
            "was made on the test set, which is a limitation).", ""]

    Path("models/ticket_choice.json").write_text(json.dumps({"model": chosen, "classes": classes}))
    Path("docs/text_report.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[out.index("## Comparison"):]))
    print("TF-IDF macro-F1:", round(macro1, 4), "| Network macro-F1:", round(macro2, 4))
    print("Check:", classify_ticket("my order has not arrived and it is late"))
    print("Saved docs/text_report.md")


if __name__ == "__main__":
    main()

