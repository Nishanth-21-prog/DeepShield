"""Pure derived views over a completed validation summary (V2.3).

Everything here is computed from the validation engine's aggregate
confusion matrix and per-class metrics only — no individual predictions
or flow records are retained or needed. Precision/recall/F1 are reused
from ``ValidationSummary.per_class_metrics`` (computed by the engine)
when present; counts (support, TP, attack->BENIGN, BENIGN->attack) are
read directly from the confusion matrix rows/columns.

Terminology (kept precise):
- *Missed attack*: an actual attack class predicted as BENIGN.
- *Misclassified as another attack*: an actual attack predicted as a
  different attack class. This is an error, but it is NOT a missed
  attack in the detection sense.
- *Detected attack*: an actual attack predicted as any attack class.
- *False alarm*: an actual BENIGN flow predicted as any attack.

Class display names/order always come from the caller (the verified
integrity metadata), never from a duplicated mapping here.
``CLASS_ORDER_V23`` records the V2.3 ordering contract by position for
tests/documentation; production display uses the metadata names.
"""

from dataclasses import dataclass

import numpy as np

BENIGN_NAME = "BENIGN"

# Ordering contract (index -> label) for the frozen 15-class model.
# The live display names are the verified metadata names ("Web Attack - …"
# for indices 12-14); positions are identical.
CLASS_ORDER_V23 = (
    "BENIGN", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk",
    "DoS Slowhttptest", "DoS slowloris", "FTP-Patator", "Heartbleed",
    "Infiltration", "PortScan", "SSH-Patator", "Web Attack - Brute Force",
    "Web Attack - Sql Injection", "Web Attack - XSS",
)


def format_percent(value: float, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def _benign_index(class_names) -> int | None:
    try:
        return list(class_names).index(BENIGN_NAME)
    except ValueError:
        return None


def _matrix_and_names(summary, class_names):
    cm = np.asarray(summary.confusion_matrix, dtype=np.int64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square, got shape {cm.shape}.")
    if class_names is None:
        per_class = getattr(summary, "per_class_metrics", None) or []
        if per_class and len(per_class) == cm.shape[0]:
            class_names = [entry["class_name"] for entry in per_class]
        else:
            class_names = [str(i) for i in range(cm.shape[0])]
    names = list(class_names)
    if len(names) != cm.shape[0]:
        raise ValueError(
            f"class_names length {len(names)} != confusion matrix size {cm.shape[0]}."
        )
    return cm, names


@dataclass(frozen=True)
class ClassMetricRow:
    index: int
    name: str
    is_benign: bool
    support: int
    true_positives: int
    precision: float
    recall: float
    f1_score: float


def class_metric_rows(summary, class_names=None) -> list[ClassMetricRow]:
    """Per-class P/R/F1 (engine values when present) in class order."""
    cm, names = _matrix_and_names(summary, class_names)
    k = len(names)
    benign_idx = _benign_index(names)
    support = cm.sum(axis=1)
    tp = np.diag(cm)
    predicted_totals = cm.sum(axis=0)
    precision = np.divide(tp, predicted_totals, out=np.zeros(k, dtype=float),
                            where=predicted_totals > 0)
    recall = np.divide(tp, support, out=np.zeros(k, dtype=float), where=support > 0)
    f1 = np.divide(2.0 * precision * recall, precision + recall,
                   out=np.zeros(k, dtype=float), where=(precision + recall) > 0)
    # Prefer the engine's per-class metrics (single source of truth).
    for entry in getattr(summary, "per_class_metrics", None) or []:
        idx = int(entry["class_index"])
        if 0 <= idx < k:
            precision[idx] = float(entry["precision"])
            recall[idx] = float(entry["recall"])
            f1[idx] = float(entry["f1_score"])
    return [
        ClassMetricRow(
            index=i, name=names[i], is_benign=(i == benign_idx),
            support=int(support[i]), true_positives=int(tp[i]),
            precision=float(precision[i]), recall=float(recall[i]),
            f1_score=float(f1[i]),
        )
        for i in range(k)
    ]


@dataclass(frozen=True)
class AttackMissRow:
    index: int
    name: str
    support: int
    correct: int  # predicted as this exact class
    detected_any_attack: int  # predicted as any attack (detected)
    missed_as_benign: int  # predicted as BENIGN (missed attack)
    misclassified_as_other_attack: int  # predicted as a different attack
    detection_recall: float  # detected_any_attack / support
    recall: float  # correct / support


@dataclass(frozen=True)
class AttackMissAnalysis:
    total_attacks: int
    correctly_detected_attacks: int  # detected as any attack (not BENIGN)
    correct_class_attacks: int  # predicted as their exact class
    attacks_as_benign: int  # missed attacks (primary NIDS failure)
    attacks_as_other_attack: int  # misclassified, but still detected as attack
    attack_detection_rate: float  # correctly_detected_attacks / total_attacks
    rows: tuple = ()


def attack_miss_analysis(summary, class_names=None) -> AttackMissAnalysis:
    cm, names = _matrix_and_names(summary, class_names)
    benign_idx = _benign_index(names)
    attack_idx = [i for i in range(len(names)) if i != benign_idx]
    rows = []
    for i in attack_idx:
        support = int(cm[i].sum())
        correct = int(cm[i, i])
        missed = int(cm[i, benign_idx]) if benign_idx is not None else 0
        detected = support - missed
        other = detected - correct
        rows.append(AttackMissRow(
            index=i, name=names[i], support=support, correct=correct,
            detected_any_attack=detected, missed_as_benign=missed,
            misclassified_as_other_attack=other,
            detection_recall=(detected / support if support else 0.0),
            recall=(correct / support if support else 0.0),
        ))
    total = sum(r.support for r in rows)
    detected_total = sum(r.detected_any_attack for r in rows)
    missed_total = sum(r.missed_as_benign for r in rows)
    return AttackMissAnalysis(
        total_attacks=total,
        correctly_detected_attacks=detected_total,
        correct_class_attacks=sum(r.correct for r in rows),
        attacks_as_benign=missed_total,
        attacks_as_other_attack=sum(r.misclassified_as_other_attack for r in rows),
        attack_detection_rate=(detected_total / total if total else 0.0),
        rows=tuple(rows),
    )


@dataclass(frozen=True)
class BenignFalseAlarmAnalysis:
    total_benign: int
    correctly_classified_benign: int
    false_alarms: int  # BENIGN predicted as any attack
    false_positive_rate: float
    # (class_index, class_name, count) for predicted attack classes.
    by_predicted_class: tuple = ()


def benign_false_alarm_analysis(summary, class_names=None) -> BenignFalseAlarmAnalysis:
    cm, names = _matrix_and_names(summary, class_names)
    benign_idx = _benign_index(names)
    if benign_idx is None:
        return BenignFalseAlarmAnalysis(0, 0, 0, 0.0, ())
    total = int(cm[benign_idx].sum())
    correct = int(cm[benign_idx, benign_idx])
    by_predicted = tuple(
        (j, names[j], int(cm[benign_idx, j]))
        for j in range(len(names)) if j != benign_idx
    )
    false_alarms = total - correct
    return BenignFalseAlarmAnalysis(
        total_benign=total,
        correctly_classified_benign=correct,
        false_alarms=false_alarms,
        false_positive_rate=(false_alarms / total if total else 0.0),
        by_predicted_class=by_predicted,
    )


def confusion_matrix(summary, class_names=None):
    """(matrix as list-of-lists, class names) — rows actual, cols predicted."""
    cm, names = _matrix_and_names(summary, class_names)
    return cm.astype(int).tolist(), names


def _abbrev(value: int) -> str:
    value = int(value)
    if value < 1000:
        return str(value)
    if value < 100_000:
        return f"{value / 1000:.1f}k"
    return f"{value // 1000}k"


# -- Text formatters: list of (line, style_key) ------------------------------
# style_key in {"", "benign", "alert", "dim", "ok"} for the screens to map.

def format_class_metrics(rows) -> list[tuple[str, str]]:
    name_w = max([len(r.name) for r in rows] + [len("CLASS")])
    lines = [
        ("CLASS-WISE DETECTION METRICS", "benign"),
        (f"{'IDX':>3}  {'CLASS':<{name_w}}  {'SUPPORT':>9}  {'TP':>8}  "
         f"{'PRECISION':>9}  {'RECALL':>8}  {'F1':>8}", "dim"),
    ]
    attack_rows = [r for r in rows if not r.is_benign]
    weakest = None
    for r in attack_rows:
        if r.support > 0 and (weakest is None or r.recall < weakest.recall):
            weakest = r
    for r in rows:
        low = (not r.is_benign) and r.support > 0 and r.recall < 0.90
        tag = "  [BENIGN]" if r.is_benign else ("  [LOW]" if low else "")
        line = (
            f"{r.index:>3}  {r.name:<{name_w}}  {r.support:>9,}  "
            f"{r.true_positives:>8,}  {format_percent(r.precision):>9}  "
            f"{format_percent(r.recall):>8}  {format_percent(r.f1_score):>8}{tag}"
        )
        style = "benign" if r.is_benign else ("alert" if low else "")
        lines.append((line, style))
    if weakest is not None:
        lines.append(("", ""))
        lines.append((
            f"Weakest attack class by recall: {weakest.name} "
            f"({format_percent(weakest.recall)} recall, support {weakest.support:,})",
            "alert" if weakest.recall < 0.90 else "",
        ))
    lines.append((
        "BENIGN is shown separately; [LOW] marks attack recall below 90%.", "dim"))
    return lines


def format_attack_miss(analysis: AttackMissAnalysis) -> list[tuple[str, str]]:
    lines = [
        ("ATTACK-MISS ANALYSIS  (attacks classified as BENIGN)", "alert"),
        (f"Total attack flows:            {analysis.total_attacks:,}", ""),
        (f"Detected as attack (any class): {analysis.correctly_detected_attacks:,}", ""),
        (f"  of which correct class:       {analysis.correct_class_attacks:,}", "dim"),
        (f"Missed — classified as BENIGN:  {analysis.attacks_as_benign:,}", "alert"),
        (f"Misclassified as other attack:  {analysis.attacks_as_other_attack:,}", ""),
        (f"Attack detection rate:          "
         f"{format_percent(analysis.attack_detection_rate, 2)}", "benign"),
        ("", ""),
        ("Per actual attack class ('missed' = predicted BENIGN; "
         "detected = predicted as any attack):", "dim"),
    ]
    if not analysis.rows:
        lines.append(("No attack flows in this run.", "dim"))
        return lines
    name_w = max(len(r.name) for r in analysis.rows)
    lines.append(
        (f"{'CLASS':<{name_w}}  {'SUPPORT':>9}  {'CORRECT':>8}  {'DETECTED':>9}  "
         f"{'MISSED->BENIGN':>14}  {'OTHER-ATK':>9}  {'DETECT.R':>9}", "dim"))
    for r in analysis.rows:
        lines.append((
            f"{r.name:<{name_w}}  {r.support:>9,}  {r.correct:>8,}  "
            f"{r.detected_any_attack:>9,}  {r.missed_as_benign:>14,}  "
            f"{r.misclassified_as_other_attack:>9,}  "
            f"{format_percent(r.detection_recall):>9}",
            "alert" if r.missed_as_benign > 0 else "",
        ))
    lines.append((
        "Attacks misclassified as another attack are errors, but they were "
        "still detected as attacks — they are not counted as missed.", "dim"))
    return lines


def format_benign_false_alarms(a: BenignFalseAlarmAnalysis) -> list[tuple[str, str]]:
    lines = [
        ("BENIGN TRAFFIC ANALYSIS  (false alarms)", "benign"),
        (f"Total BENIGN flows:             {a.total_benign:,}", ""),
        (f"Correctly classified BENIGN:    {a.correctly_classified_benign:,}", ""),
        (f"False alarms (BENIGN -> attack): {a.false_alarms:,}",
         "alert" if a.false_alarms else ""),
        (f"BENIGN false-positive rate:     "
         f"{format_percent(a.false_positive_rate, 2)}", "benign"),
        ("", ""),
        ("False alarms by predicted attack class:", "dim"),
    ]
    nonzero = [(i, n, c) for i, n, c in a.by_predicted_class if c > 0]
    if a.total_benign == 0:
        lines.append(("No BENIGN flows in this run.", "dim"))
    elif not nonzero:
        lines.append(("No false alarms in this run.", "dim"))
    else:
        name_w = max(len(n) for _, n, _ in nonzero)
        for _, name, count in sorted(nonzero, key=lambda t: (-t[2], t[0])):
            share = (count / a.false_alarms) if a.false_alarms else 0.0
            lines.append((
                f"  {name:<{name_w}}  {count:>9,}  ({format_percent(share, 1)})",
                "alert",
            ))
    lines.append((
        "False alarms (BENIGN -> attack) are the opposite error direction "
        "to attacks missed as BENIGN.", "dim"))
    return lines


def format_confusion_matrix_detail(matrix, class_names, selected: int):
    """Selected-row detail + compact full grid (rows=actual, cols=predicted)."""
    k = len(class_names)
    selected = max(0, min(int(selected), k - 1)) if k else 0
    support = int(sum(matrix[selected])) if k else 0
    lines = [
        ("CONFUSION MATRIX  (rows = actual, columns = predicted)", "benign"),
        (f"Selected actual class: [{selected}] {class_names[selected]}"
         f"  (support {support:,})", "benign"),
        ("Use up/down arrows to select another actual class. Esc returns.", "dim"),
        ("", ""),
        ("Predicted breakdown for the selected actual class:", "dim"),
    ]
    for j, name in enumerate(class_names):
        count = int(matrix[selected][j])
        pct = (count / support) if support else 0.0
        marker = "  [correct]" if j == selected else ""
        lines.append((
            f"  -> [{j}] {name}: {count:,} ({format_percent(pct)}){marker}",
            "ok" if j == selected else "",
        ))
    lines.append(("", ""))
    lines.append(("Compact full matrix (abbreviated counts; "
                  "diagonal = correct):", "dim"))
    cell_w = 6
    header = "     " + "".join(f"{j:>{cell_w}}" for j in range(k))
    lines.append((header, "dim"))
    for i, name in enumerate(class_names):
        label = f"[{i}] {name}"[:24]
        row = "".join(f"{_abbrev(matrix[i][j]):>{cell_w}}" for j in range(k))
        lines.append((f"{label:<24} {row}", "benign" if i == selected else ""))
    return lines


__all__ = [
    "BENIGN_NAME", "CLASS_ORDER_V23", "format_percent",
    "ClassMetricRow", "class_metric_rows",
    "AttackMissRow", "AttackMissAnalysis", "attack_miss_analysis",
    "BenignFalseAlarmAnalysis", "benign_false_alarm_analysis",
    "confusion_matrix", "format_class_metrics", "format_attack_miss",
    "format_benign_false_alarms", "format_confusion_matrix_detail",
]
