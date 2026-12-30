import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix


from numbers import Integral, Real
from src.preprocessing import N_SPLITS

DECISION_THRESHOLD = 0.5
COST_FN = 5
COST_FP = 1

PREDICTION_COLUMNS = [
    "row_id", "fold", "model", "variant",
    "y_true", "y_pred", "y_score"
]

GROUP_COLUMNS = ["model", "variant"]


def make_model_pipeline(template, classifier):
    """Verbindet neue Kopien von Transformator und Klassifikator zu einer Pipeline."""
    return Pipeline([("preprocessor", clone(template)), ("classifier", clone(classifier))])

def positive_scores(model, X):
    """Liefert die Scores der Modellklasse 1. Deren Spalte ergibt sich aus classes_."""
    positive = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(positive) != 1:
        raise ValueError("Die positive Klasse 1 ist nicht eindeutig vorhanden.")
    return model.predict_proba(X)[:, positive[0]]

def apply_threshold(y_score):
    """Ordnet Scores ab der festen Schwelle der positiven Klasse zu."""
    return (np.asarray(y_score) >= DECISION_THRESHOLD).astype(int)

def check_predictions(predictions, y, splits, variants):
    """Prüft Aufbau, Typen, Vollständigkeit und Zuordnung einer Vorhersagetabelle."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(list(predictions.columns) == PREDICTION_COLUMNS, "Spalten weichen ab.")
    require(not predictions.isna().to_numpy().any(), "Fehlende Werte in der Vorhersagetabelle.")
    require(predictions["model"].map(lambda name: isinstance(name, str) and bool(name.strip())).all(),
            "Ein gültiger Modellname ist erforderlich.")
    for name in ("row_id", "fold", "y_true", "y_pred"):
        require(pd.api.types.is_integer_dtype(predictions[name]), f"{name} ist nicht ganzzahlig.")
    require(pd.api.types.is_float_dtype(predictions["y_score"]), "y_score ist keine Gleitkommazahl.")
    # Fehlende und unendliche Werte liegen ebenfalls nicht im zulässigen Intervall.
    require(predictions["y_score"].between(0, 1).all(), "Score fehlt oder liegt außerhalb von [0, 1].")
    require(predictions["y_pred"].eq(apply_threshold(predictions["y_score"])).all(),
            "Label und Schwelle passen nicht zusammen.")
    require(predictions["model"].nunique(dropna=False) == 1, "Modellname ist nicht eindeutig.")
    require(set(predictions["variant"]) == set(variants), "Varianten weichen ab.")
    require(not predictions.duplicated(["model", "variant", "row_id"]).any(), "Doppelte Vorhersage.")

    # Erwarteter Fold je row_id nach den gemeinsamen Aufteilungen.
    expected_fold = pd.concat(
        [pd.Series(fold, index=y.index[val_idx]) for fold, (_, val_idx) in enumerate(splits, start=1)]
    )
    for variant, part in predictions.groupby("variant"):
        part = part.set_index("row_id")
        require(part.index.symmetric_difference(y.index).empty, f"Unvollständige Fälle: {variant}")
        require(part["fold"].eq(expected_fold.reindex(part.index)).all(), f"Falscher Fold: {variant}")
        require(part["y_true"].eq(y.reindex(part.index)).all(), f"Falscher Zielwert: {variant}")

def predict_folds(classifier, templates, X, y, splits, *, model_name, keep_models=()):
    """Erzeugt geprüfte Out-of-Fold-Vorhersagen für alle Varianten.

    keep_models enthält optional Paare (Variante, Fold). Dann gibt die Funktion zusätzlich
    ein Wörterbuch mit den dabei angepassten Pipelines zurück.
    """
    if not X.index.equals(y.index):
        raise ValueError("Merkmale und Zielwerte haben verschiedene Indizes.")
    available = {(variant, fold) for variant in templates for fold in range(1, len(splits) + 1)}
    if not set(keep_models) <= available:
        raise ValueError("keep_models enthält eine unbekannte Kombination.")

    parts, kept = [], {}
    for variant, template in templates.items():
        for fold, (fit_idx, val_idx) in enumerate(splits, start=1):
            pipeline = make_model_pipeline(template, classifier)
            pipeline.fit(X.iloc[fit_idx], y.iloc[fit_idx])
            y_score = positive_scores(pipeline, X.iloc[val_idx])
            parts.append(pd.DataFrame({
                "row_id": X.index[val_idx],
                "fold": fold,
                "model": model_name,
                "variant": variant,
                "y_true": y.iloc[val_idx].to_numpy(),
                "y_pred": apply_threshold(y_score),
                "y_score": y_score,
            }))
            if (variant, fold) in keep_models:
                kept[variant, fold] = pipeline

    predictions = pd.concat(parts, ignore_index=True)
    check_predictions(predictions, y, splits, templates)
    return (predictions, kept) if keep_models else predictions

def validate_metric_inputs(y_true, y_score):
    """Wandelt die Eingaben in Zahlenfelder um und weist ungültige Werte zurück."""
    y_true = pd.Series(y_true).to_numpy(dtype=float, na_value=np.nan)
    y_score = pd.Series(y_score).to_numpy(dtype=float, na_value=np.nan)
    if len(y_true) == 0 or len(y_true) != len(y_score):
        raise ValueError("Klassen und Scores müssen gleich lang und nicht leer sein.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Tatsächliche Klassen müssen die Modellcodes 0 oder 1 haben.")
    if not (np.isfinite(y_score) & (y_score >= 0) & (y_score <= 1)).all():
        raise ValueError("Scores müssen endlich sein und in [0, 1] liegen.")
    return y_true.astype(int), y_score

def confusion_counts(y_true, y_pred):
    """Zählt TN, FP, FN und TP. Zeilen sind tatsächliche, Spalten vorhergesagte Klassen."""
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp}

def misclassification_cost(counts):
    """Berechnet die Gesamtkosten 5 * FN + FP nach der festgelegten Kostenmatrix."""
    return COST_FN * counts["FN"] + COST_FP * counts["FP"]

def ratio(numerator, denominator):
    """Teilt zwei Zahlen. Ein Nenner von 0 ergibt NaN für nicht bestimmbar."""
    return numerator / denominator if denominator else np.nan

def accuracy_metrics(counts):
    """Berechnet Accuracy und Balanced Accuracy aus den vier Einträgen der Matrix."""
    positives, negatives = counts["TP"] + counts["FN"], counts["TN"] + counts["FP"]
    tpr, tnr = ratio(counts["TP"], positives), ratio(counts["TN"], negatives)
    return {
        "Accuracy": ratio(counts["TP"] + counts["TN"], positives + negatives),
        "Balanced Accuracy": (tpr + tnr) / 2,
    }

def precision_recall_f1(counts):
    """Berechnet Precision, Recall und F1 direkt aus den Einträgen der Matrix."""
    tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
    return {
        "Precision": ratio(tp, tp + fp),
        "Recall": ratio(tp, tp + fn),
        "F1": ratio(2 * tp, 2 * tp + fp + fn),
    }

def roc_auc(y_true, y_score):
    """Berechnet die ROC-AUC der positiven Klasse 1. NaN, wenn eine Klasse fehlt."""
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))

def average_precision(y_true, y_score):
    """Berechnet die Average Precision der Klasse 1. NaN, wenn positive Fälle fehlen."""
    if not np.any(np.asarray(y_true) == 1):
        return np.nan
    return float(average_precision_score(y_true, y_score))

def brier_score(y_true, y_score):
    """Berechnet den mittleren quadratischen Fehler der Scores für Klasse 1."""
    return float(brier_score_loss(y_true, y_score, pos_label=1))

def compute_metrics(y_true, y_score):
    """Berechnet alle Kennzahlen aus tatsächlichen Klassen und ungerundeten Scores."""
    y_true, y_score = validate_metric_inputs(y_true, y_score)
    counts = confusion_counts(y_true, apply_threshold(y_score))
    cost = misclassification_cost(counts)
    return {
        **counts,
        **accuracy_metrics(counts),
        **precision_recall_f1(counts),
        "ROC-AUC": roc_auc(y_true, y_score),
        "Average Precision": average_precision(y_true, y_score),
        "Brier Score": brier_score(y_true, y_score),
        "Gesamtkosten": cost,
        "Kosten je Fall": cost / len(y_true),
    }

control_true = np.array([0, 0, 0, 1, 1])
control_score = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
COUNT_METRICS = ["TN", "FP", "FN", "TP", "Gesamtkosten"]

AVERAGED_METRICS = [name for name in compute_metrics(control_true, control_score) if name not in COUNT_METRICS]