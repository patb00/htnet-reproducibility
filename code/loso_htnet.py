#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
loso_htnet.py — puni LOSO protokol za HTNet na kombiniranoj bazi 3DB

Radi jednako na prijenosniku i na Kaggleu. Nakon svake iteracije sprema rezultat na disk,
pa se prekinuta sesija nastavlja bez gubitka — bitno zbog Kaggleovog ograničenja od 12 h.

Pokretanje:
    python loso_htnet.py --epochs 800 --batch 128 --accum 2
    python loso_htnet.py --epochs 800 --batch 256              # ako ima >= 16 GB VRAM
    python loso_htnet.py --limit 3                             # samo prve 3 iteracije, za probu

Nastavak nakon prekida: pokreni istu naredbu, gotove se iteracije preskaču.

--------------------------------------------------------------------------------
Zašto se bilježe DVIJE mjere
--------------------------------------------------------------------------------
main_HTNet.py u svakoj epohi provjerava točnost na ispitnom skupu i pamti predikcije
iz epohe s najboljom točnošću (redci 291-300). U LOSO protokolu ispitni skup je
izostavljeni sudionik i drugog skupa nema, pa je to odabir modela na podacima na kojima
se mjeri. Objavljeni rezultat (`best_UF1`) je time optimistično pristran.

Ovaj skript zato bilježi oboje:
    zavrsna   - predikcije iz zadnje epohe, bez odabira        <- poštena mjera
    najbolja  - predikcije iz epohe s najboljom ispitnom točnošću <- kako radi izvorni kod

Razlika između te dvije brojke sama je po sebi rezultat.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

OVDJE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("HTNET_REPO", os.path.join(OVDJE, "repozitoriji", "HTNet"))
IZLAZ = os.environ.get("HTNET_OUT", os.path.join(OVDJE, "rezultati_loso_htnet"))

LR = 0.00005          # main_HTNet.py:162
SJEME = 42            # repozitorij ga ne postavlja; HFA-Net rad koristi 42


def postavi_sjeme(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def ucitaj_regije(cache):
    """MTCNN + izrezivanje za svih 442 uzorka. Sprema se u međuspremnik jer traje ~8 s."""
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return {k: list(v) for k, v in d.items()}
    sys.path.insert(0, REPO)
    from main_HTNet import crop_optical_flow_block
    stara = os.getcwd()
    os.chdir(REPO)
    try:
        regije = crop_optical_flow_block()
    finally:
        os.chdir(stara)
    np.savez_compressed(cache, **{k: np.array(v) for k, v in regije.items()})
    return regije


def ucitaj_popis(baza):
    """Procitaj oznake iz CSV-a repozitorija i po potrebi filtriraj na jednu bazu.

    Vraca popis (kljuc_slike, sudionik, oznaka). Kljuc odgovara nacinu na koji
    main_HTNet.py:65-66 imenuje uzorke: "<sub>_<filename_o> .png" (razmak je namjeran).
    """
    import pandas as pd
    df = pd.read_csv(os.path.join(REPO, "combined_3_class2_for_optical_flow.csv"))
    if baza != "3db":
        df = df[df["dataset"] == baza]
        if df.empty:
            raise SystemExit(f"nepoznata baza {baza!r}; dostupno: samm, casme2, smic, 3db")
    stavke = []
    for _, r in df.iterrows():
        kljuc = f"{r['sub']}_{r['filename_o']} .png"
        stavke.append((kljuc, str(r["sub"]), int(r["label"])))
    return stavke


def mozaik(regije, kljuc):
    """Ulaz u model: 28x28 mozaik od cetiri regije 14x14 (main_HTNet.py:200-218).

        [ l_eye | l_lips ]
        [ r_eye | r_lips ]
    """
    import cv2
    gore = cv2.hconcat([regije[kljuc][0], regije[kljuc][1]])
    dolje = cv2.hconcat([regije[kljuc][3], regije[kljuc][4]])
    return cv2.vconcat([gore, dolje])


def podaci_iteracije(sudionik, regije, stavke):
    """LOSO podjela: izostavljeni sudionik je ispitni skup, ostali su za treniranje."""
    tr = ([], [], [])
    te = ([], [], [])
    for kljuc, sud, oznaka in stavke:
        cilj = te if sud == sudionik else tr
        cilj[0].append(oznaka)
        cilj[1].append(mozaik(regije, kljuc))
        cilj[2].append(kljuc)
    return tr, te


def jedna_iteracija(sudionik, regije, stavke, args, uredaj):
    from Model import HTNet

    (y_tr, x_tr, _), (y_te, x_te, imena_te) = podaci_iteracije(sudionik, regije, stavke)

    postavi_sjeme(SJEME)
    model = HTNet(image_size=28, patch_size=7, dim=256, heads=3, num_hierarchies=3,
                  block_repeats=(2, 2, 10), num_classes=3).to(uredaj)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    kriterij = nn.CrossEntropyLoss()   # bez tezina, kao u repozitoriju

    X_tr = torch.Tensor(np.array(x_tr)).permute(0, 3, 1, 2)
    Y_tr = torch.Tensor(y_tr).to(dtype=torch.long)
    X_te = torch.Tensor(np.array(x_te)).permute(0, 3, 1, 2).to(uredaj)
    Y_te = torch.Tensor(y_te).to(dtype=torch.long)
    dl_tr = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=args.batch, shuffle=True)

    najbolja_tocnost, najbolje_pred = -1.0, None
    t0 = time.perf_counter()
    for epoha in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        for i, (xb, yb) in enumerate(dl_tr):
            xb, yb = xb.to(uredaj), yb.to(uredaj)
            l = kriterij(model(xb), yb) / args.accum
            l.backward()
            if (i + 1) % args.accum == 0 or (i + 1) == len(dl_tr):
                opt.step()
                opt.zero_grad()

        model.eval()
        with torch.no_grad():
            pred = model(X_te).argmax(1).cpu()
        tocnost = (pred == Y_te).float().mean().item()
        if tocnost >= najbolja_tocnost:          # >= kao u izvornom kodu
            najbolja_tocnost = tocnost
            najbolje_pred = pred.tolist()

    return {
        "sudionik": sudionik,
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "imena": imena_te,
        "istina": y_te,
        "pred_zavrsna": pred.tolist(),
        "pred_najbolja": najbolje_pred,
        "tocnost_zavrsna": (pred == Y_te).float().mean().item(),
        "tocnost_najbolja": najbolja_tocnost,
        "sekundi": round(time.perf_counter() - t0, 1),
    }


def zbroji(putanja_izlaza):
    """Akumuliraj predikcije svih iteracija pa izracunaj UF1 i UAR (mer_eval.py)."""
    sys.path.insert(0, OVDJE)
    from mer_eval import LOSOAccumulator

    rez = {}
    for kljuc in ("pred_zavrsna", "pred_najbolja"):
        acc = LOSOAccumulator()
        for ime in sorted(os.listdir(putanja_izlaza)):
            if not ime.endswith(".json"):
                continue
            d = json.load(open(os.path.join(putanja_izlaza, ime), encoding="utf-8"))
            acc.add_fold(d["sudionik"], d["istina"], d[kljuc])
        r = acc.result()
        rez[kljuc] = {"uf1": r.uf1, "uar": r.uar, "tocnost": r.accuracy}
    return rez


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--dataset", default="3db",
                    help="samm | casme2 | smic | 3db (zadano: 3db)")
    ap.add_argument("--amp", action="store_true", help="mjesovita preciznost fp16")
    ap.add_argument("--limit", type=int, default=None, help="pokreni samo prvih N iteracija")
    ap.add_argument("--out", default=IZLAZ)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, REPO)
    uredaj = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"repozitorij : {REPO}")
    print(f"izlaz       : {args.out}")
    print(f"uređaj      : {uredaj}"
          f" ({torch.cuda.get_device_name(0) if uredaj.type == 'cuda' else '-'})")
    print(f"torch       : {torch.__version__}  |  sjeme: {SJEME}")
    print(f"postavke    : {args.epochs} epoha, serija {args.batch} x akum {args.accum}"
          f" = efektivno {args.batch * args.accum}, lr {LR}")

    regije = ucitaj_regije(os.path.join(args.out, "_regije.npz"))
    stavke = ucitaj_popis(args.dataset)
    sudionici = sorted({sub for _, sub, _ in stavke})
    if args.limit:
        sudionici = sudionici[:args.limit]
    rasp = {k: sum(1 for _, _, o in stavke if o == k) for k in (0, 1, 2)}
    print(f"baza        : {args.dataset}  |  {len(stavke)} uzoraka, {len(sudionici)} sudionika")
    print(f"po klasama  : negativno {rasp[0]}, pozitivno {rasp[1]}, iznenađenje {rasp[2]}")
    print(f"iteracija   : {len(sudionici)}\n")

    t_uk = time.perf_counter()
    for n, sud in enumerate(sudionici, 1):
        put = os.path.join(args.out, f"{sud}.json")
        if os.path.exists(put):
            print(f"[{n:>2}/{len(sudionici)}] {sud:<8} već gotovo, preskačem")
            continue
        r = jedna_iteracija(sud, regije, stavke, args, uredaj)
        json.dump(r, open(put, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        proteklo = time.perf_counter() - t_uk
        preostalo = proteklo / n * (len(sudionici) - n)
        print(f"[{n:>2}/{len(sudionici)}] {sud:<8} {r['sekundi']:>6.1f} s  "
              f"test {r['n_test']:>2}  završna {r['tocnost_zavrsna']:.3f}  "
              f"najbolja {r['tocnost_najbolja']:.3f}   preostalo ~{preostalo/3600:.1f} h")

    print("\n" + "=" * 62)
    rez = zbroji(args.out)
    for kljuc, opis in [("pred_zavrsna", "završna epoha (poštena mjera)"),
                        ("pred_najbolja", "najbolja epoha (kako radi izvorni kod)")]:
        r = rez[kljuc]
        print(f"{opis:<40s} UF1 {r['uf1']:.4f}  UAR {r['uar']:.4f}  toč. {r['tocnost']:.4f}")
    print("=" * 62)
    objavljeno = {"3db": "UF1 0.8603  UAR 0.8475", "samm": "UF1 0.8131  UAR 0.8124",
                  "casme2": "UF1 0.9532  UAR 0.9516", "smic": "UF1 0.8049  UAR 0.7905"}
    print(f"HTNet objavljeno za {args.dataset} [2]:" .ljust(41)
          + objavljeno.get(args.dataset, "-")
          + ("   (uz treniranje na 3DB!)" if args.dataset != "3db" else ""))
    json.dump(rez, open(os.path.join(args.out, "_sazetak.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
