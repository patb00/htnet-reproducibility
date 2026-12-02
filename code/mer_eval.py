#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mer_eval.py — evaluacija prepoznavanja mikroekspresija (MER)

Modul je namjerno neutralan na protokol: radi i za SDE (jedna baza) i za
CDE / 3DB-composite (SMIC + CASME II + SAMM spojene, 3 klase), pa ga ne treba
prepisivati ovisno o tome što mentor odluči.

Ključna stvar zbog koje ovaj modul postoji: UF1 i UAR se NE računaju kao prosjek
mjera po LOSO iteracijama. TP, FP i FN se akumuliraju preko SVIH iteracija, pa se
tek onda računa F1 po klasi i njihov nevagani prosjek. Tako je definirano u
µ-BERT, HTNet i HFA-Net radovima. Razlika nije kozmetička — vidi test_mer_eval.py.

Autor: Patrik Božić
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Mapiranje oznaka u tri klase (MEGC 2019 / CDE protokol)
# --------------------------------------------------------------------------
# pozitivno = happiness
# negativno = sadness, disgust, contempt, fear, anger, repression*
# iznenađenje = surprise
#
# *Napomena o "repression": iz CASME II se u MEGC 2019 mapiranju izostavlja SAMO
# klasa "others". Provjera aritmetikom, na sastavu iz izvornog rada baze
# (sreća 33, gađenje 60, iznenađenje 25, potiskivanje 27, ostalo 102 = 247):
#     247 - 102 (others)              = 145  <- objavljeno
#     247 - 102 (others) - 27 (repr.) = 118  <- pogrešno
# Dakle "repression" MORA ići u negativno. Ranija inačica ovog modula ga je
# izostavljala i davala 118 uzoraka.
#
# Preostaje razlika od jednog uzorka: ovim mapiranjem izlazi negativno 87 i
# pozitivno 33, dok HTNet Tablica 1 navodi 88 i 32. Uzrok je revidirana inačica
# oznaka CASME II korištena u MEGC 2019, koja se u jednom uzorku razlikuje od
# tablice u izvornom radu baze. check_cde_counts() će to prijaviti kao odstupanje
# od 1 uzorka - to je očekivano i nije greška u mapiranju.

CLASSES_3 = ("negative", "positive", "surprise")

LABEL_MAP_3: Dict[str, Dict[str, str]] = {
    "casme2": {
        "happiness": "positive",
        "disgust": "negative",
        "sadness": "negative",
        "fear": "negative",
        "surprise": "surprise",
        "repression": "negative",
        # samo "others" se izostavlja (v. napomenu gore)
    },
    "samm": {
        "happiness": "positive",
        "anger": "negative",
        "contempt": "negative",
        "disgust": "negative",
        "fear": "negative",
        "sadness": "negative",
        "surprise": "surprise",
        # "others" se izostavlja
    },
    "smic": {
        "positive": "positive",
        "negative": "negative",
        "surprise": "surprise",
    },
}

# Objavljeni broj uzoraka po bazi u 3DB-composite (za provjeru da si dobro mapirao).
# Izvor: HTNet (Wang i sur., 2024), Tablica 1; HFA-Net (Zhang i sur., 2025), Tablica 1.
EXPECTED_CDE_COUNTS = {
    "smic": {"total": 164, "negative": 70, "positive": 51, "surprise": 43, "subjects": 16},
    "casme2": {"total": 145, "negative": 88, "positive": 32, "surprise": 25, "subjects": 24},
    "samm": {"total": 133, "negative": 92, "positive": 26, "surprise": 15, "subjects": 28},
}
EXPECTED_3DB = {"total": 442, "negative": 250, "positive": 109, "surprise": 83, "subjects": 68}


def map_to_three_classes(
    database: str, labels: Sequence[str]
) -> Tuple[List[int], List[int]]:
    """Mapiraj izvorne oznake baze u tri klase.

    Vraća (indeksi_zadržanih_uzoraka, ciljne_oznake_kao_int).
    Uzorci koji se ne mapiraju (npr. CASME II "others") se izostavljaju.
    """
    db = database.lower().replace(" ", "").replace("-", "")
    if db in ("casmeii", "casme_ii"):
        db = "casme2"
    if db not in LABEL_MAP_3:
        raise ValueError(
            "Nepoznata baza %r. Podržano: %s" % (database, list(LABEL_MAP_3))
        )
    mapping = LABEL_MAP_3[db]
    keep: List[int] = []
    out: List[int] = []
    for i, lab in enumerate(labels):
        key = str(lab).strip().lower()
        if key in mapping:
            keep.append(i)
            out.append(CLASSES_3.index(mapping[key]))
    return keep, out


def check_cde_counts(database: str, mapped_labels: Sequence[int],
                     n_subjects: int | None = None) -> List[str]:
    """Usporedi svoj broj uzoraka po klasi s objavljenim. Vraća popis odstupanja."""
    db = database.lower()
    if db not in EXPECTED_CDE_COUNTS:
        return ["Nema referentnih brojki za bazu %r." % database]
    exp = EXPECTED_CDE_COUNTS[db]
    problems: List[str] = []
    if len(mapped_labels) != exp["total"]:
        problems.append(
            "Broj uzoraka: %d, objavljeno %d." % (len(mapped_labels), exp["total"])
        )
    for ci, cname in enumerate(CLASSES_3):
        got = int(np.sum(np.asarray(mapped_labels) == ci))
        if got != exp[cname]:
            problems.append("Klasa %s: %d, objavljeno %d." % (cname, got, exp[cname]))
    if n_subjects is not None and n_subjects != exp["subjects"]:
        problems.append(
            "Broj sudionika: %d, objavljeno %d." % (n_subjects, exp["subjects"])
        )
    return problems


# --------------------------------------------------------------------------
# Akumulator zabune preko LOSO iteracija
# --------------------------------------------------------------------------
@dataclass
class MERResult:
    uf1: float
    uar: float
    accuracy: float
    f1_per_class: Dict[str, float]
    recall_per_class: Dict[str, float]
    confusion: np.ndarray
    n_samples: int
    n_folds: int

    def summary(self) -> str:
        lines = [
            "UF1      = %.4f" % self.uf1,
            "UAR      = %.4f" % self.uar,
            "Točnost  = %.4f  (za usporedbu, ne prijavljuje se kao glavna mjera)" % self.accuracy,
            "Uzoraka  = %d, iteracija = %d" % (self.n_samples, self.n_folds),
            "",
            "%-12s %8s %8s" % ("klasa", "F1", "odziv"),
        ]
        for c in self.f1_per_class:
            lines.append("%-12s %8.4f %8.4f" % (c, self.f1_per_class[c],
                                                self.recall_per_class[c]))
        lines += ["", "Matrica zabune (redovi = istina, stupci = predikcija):",
                  "%-12s %s" % ("", " ".join("%8s" % c for c in self.f1_per_class))]
        names = list(self.f1_per_class)
        for i, row in enumerate(self.confusion):
            lines.append("%-12s %s" % (names[i], " ".join("%8d" % v for v in row)))
        return "\n".join(lines)


class LOSOAccumulator:
    """Skuplja predikcije kroz LOSO iteracije i računa UF1/UAR ispravno.

    Primjer:
        acc = LOSOAccumulator(class_names=CLASSES_3)
        for subject in subjects:
            y_pred = model_predict(...)          # jedna iteracija
            acc.add_fold(subject, y_true, y_pred)
        rez = acc.result()
        print(rez.summary())
    """

    def __init__(self, class_names: Sequence[str] = CLASSES_3):
        self.class_names = list(class_names)
        self.C = len(self.class_names)
        self.confusion = np.zeros((self.C, self.C), dtype=np.int64)
        self.folds: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()

    def add_fold(self, subject: str, y_true: Iterable[int], y_pred: Iterable[int]) -> None:
        yt = np.asarray(list(y_true), dtype=int)
        yp = np.asarray(list(y_pred), dtype=int)
        if yt.shape != yp.shape:
            raise ValueError("y_true i y_pred moraju biti iste dužine.")
        if yt.size == 0:
            return
        if yt.min() < 0 or yt.max() >= self.C or yp.min() < 0 or yp.max() >= self.C:
            raise ValueError("Oznake moraju biti u rasponu 0..%d." % (self.C - 1))
        for t, p in zip(yt, yp):
            self.confusion[t, p] += 1
        self.folds[str(subject)] = (int(yt.size), int(np.sum(yt == yp)))

    # -- mjere ------------------------------------------------------------
    def result(self) -> MERResult:
        cm = self.confusion
        f1s, recalls = {}, {}
        for i, name in enumerate(self.class_names):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum() - tp)
            fn = int(cm[i, :].sum() - tp)
            n_i = int(cm[i, :].sum())
            denom = 2 * tp + fp + fn
            f1s[name] = (2.0 * tp / denom) if denom else 0.0
            recalls[name] = (tp / n_i) if n_i else 0.0
        total = int(cm.sum())
        correct = int(np.trace(cm))
        return MERResult(
            uf1=float(np.mean(list(f1s.values()))),
            uar=float(np.mean(list(recalls.values()))),
            accuracy=(correct / total) if total else 0.0,
            f1_per_class=f1s,
            recall_per_class=recalls,
            confusion=cm.copy(),
            n_samples=total,
            n_folds=len(self.folds),
        )

    def result_wrong_way(self) -> Tuple[float, float]:
        """NAMJERNO pogrešan izračun: prosjek mjera po iteracijama.

        Postoji samo da u radu možeš pokazati koliko se razlikuje od ispravnog.
        Ne prijavljuj ovu brojku kao rezultat.
        """
        raise NotImplementedError(
            "Za ovu usporedbu trebaju pojedinačne predikcije po iteraciji; "
            "koristi uf1_uar_per_fold_average() iz ovog modula."
        )

    def per_fold_table(self) -> str:
        lines = ["%-14s %8s %8s" % ("sudionik", "uzoraka", "točno")]
        for s, (n, ok) in self.folds.items():
            lines.append("%-14s %8d %8d" % (s, n, ok))
        return "\n".join(lines)


def uf1_uar(y_true: Sequence[int], y_pred: Sequence[int],
            class_names: Sequence[str] = CLASSES_3) -> MERResult:
    """Jednokratni izračun na svim predikcijama odjednom (bez podjele po iteracijama)."""
    acc = LOSOAccumulator(class_names)
    acc.add_fold("all", y_true, y_pred)
    return acc.result()


def uf1_uar_per_fold_average(
    folds: Sequence[Tuple[Sequence[int], Sequence[int]]],
    class_names: Sequence[str] = CLASSES_3,
) -> Tuple[float, float]:
    """POGREŠAN pristup — prosjek UF1/UAR po iteracijama.

    Služi isključivo za demonstraciju u Raspravi. Kod LOSO-a je po iteraciji često
    samo nekoliko uzoraka (a neke klase nijedan), pa je ovaj prosjek pristran.
    """
    u1, ua = [], []
    for y_true, y_pred in folds:
        r = uf1_uar(y_true, y_pred, class_names)
        u1.append(r.uf1)
        ua.append(r.uar)
    return float(np.mean(u1)), float(np.mean(ua))


# --------------------------------------------------------------------------
# LOSO podjela
# --------------------------------------------------------------------------
def loso_splits(subjects: Sequence[str]) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Vrati [(sudionik, indeksi_treninga, indeksi_testa), ...].

    Broj iteracija = broj različitih sudionika. Za 3DB-composite to je 68.
    """
    subj = np.asarray([str(s) for s in subjects])
    out = []
    for s in sorted(set(subj.tolist())):
        test = np.where(subj == s)[0]
        train = np.where(subj != s)[0]
        out.append((s, train, test))
    return out


def assert_no_subject_leakage(subjects: Sequence[str],
                              train_idx: Sequence[int],
                              test_idx: Sequence[int]) -> None:
    """Provjeri da isti sudionik nije i u treningu i u testu.

    Ovo je najčešća i najskuplja greška u MER-u — rezultati izgledaju odlično,
    a rad je nevaljan. Pozovi u svakoj iteraciji.
    """
    subj = np.asarray([str(s) for s in subjects])
    overlap = set(subj[list(train_idx)]) & set(subj[list(test_idx)])
    if overlap:
        raise AssertionError(
            "Propuštanje sudionika između treninga i testa: %s" % sorted(overlap)
        )


# --------------------------------------------------------------------------
# Dnevnik eksperimenata
# --------------------------------------------------------------------------
EXPERIMENT_FIELDS = [
    "datum", "model", "baza", "protokol", "klase", "sjeme",
    "stopa_ucenja", "batch", "epohe", "opticki_tok", "apex_izvor",
    "uf1", "uar", "tocnost", "parametri_M", "vrijeme_treninga_min",
    "hardver", "verzije", "napomena",
]


def log_experiment(path: str, **kwargs) -> None:
    """Dopiši red u CSV dnevnik eksperimenata. Nepoznata polja se ignoriraju."""
    import csv
    import datetime
    import os

    row = {k: "" for k in EXPERIMENT_FIELDS}
    row["datum"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    for k, v in kwargs.items():
        if k in row:
            row[k] = v
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPERIMENT_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------
# Objavljene brojke za usporedbu (izvori u biljeske_poglavlje_5.md)
# --------------------------------------------------------------------------
PUBLISHED = {
    # model: {baza: (UF1, UAR)}
    "u-BERT": {"3db": (0.8903, 0.8842), "casme2_5": (0.8553, 0.8348),
               "samm_5": (0.8386, 0.8475), "smic_3": (0.8550, 0.8384)},
    "HTNet": {"3db": (0.8603, 0.8475), "smic": (0.8049, 0.7905),
              "casme2": (0.9532, 0.9516), "samm": (0.8131, 0.8124)},
    "HFA-Net": {"3db": (0.8800, 0.8660), "smic": (0.7786, 0.7786),
                "casme2": (0.9738, 0.9754), "samm": (0.9002, 0.8938)},
}


def compare_to_published(model: str, dataset: str, uf1: float, uar: float) -> str:
    """Ispiši razliku svojih brojki od objavljenih."""
    ref = PUBLISHED.get(model, {}).get(dataset)
    if ref is None:
        return "Nema objavljene brojke za %s / %s." % (model, dataset)
    d1, d2 = uf1 - ref[0], uar - ref[1]
    return ("%s na %s: UF1 %.4f (objavljeno %.4f, razlika %+.4f), "
            "UAR %.4f (objavljeno %.4f, razlika %+.4f)"
            % (model, dataset, uf1, ref[0], d1, uar, ref[1], d2))


if __name__ == "__main__":
    # mali demo
    rng = np.random.default_rng(42)
    acc = LOSOAccumulator()
    for s in range(68):
        n = int(rng.integers(3, 12))
        yt = rng.integers(0, 3, n)
        yp = np.where(rng.random(n) < 0.85, yt, rng.integers(0, 3, n))
        acc.add_fold("s%02d" % s, yt, yp)
    r = acc.result()
    print(r.summary())
    print()
    print(compare_to_published("HTNet", "3db", r.uf1, r.uar))
