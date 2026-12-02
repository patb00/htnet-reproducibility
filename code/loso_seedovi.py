#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
loso_seedovi.py — LOSO za HTNet po bazi, s više sjemena, uz bilježenje svake epohe

Proširenje skripte loso_htnet.py za rad za INFOTEH. Postupak treniranja je isti
(HTNet, Adam, lr 5e-5, 800 epoha, cijeli skup za treniranje u jednoj seriji, bez
težina klasa), ali se za svaku iteraciju i SVAKU epohu spremaju izlazi modela
(logiti) za izostavljenog sudionika. Iz jednog pokretanja onda se naknadno, bez
ponovnog treniranja, mogu izračunati svi načini odabira epohe:

  - završna epoha (bez odabira)
  - epoha s najboljom ispitnom točnošću po iteraciji (kako radi izvorni kod)
  - jedna zajednička epoha za sve iteracije
  - fiksna epoha prenesena s druge baze (bez uvida u ispitne podatke)
  - prosjek izlaza zadnjih N epoha (bez odabira)

To radi analiza_seedovi.py.

Pokretanje (primjeri):
    python loso_seedovi.py --datasets samm                       # 5 sjemena, SAMM
    python loso_seedovi.py --datasets samm casme2 smic           # sve tri baze, preko noći
    python loso_seedovi.py --datasets samm --seeds 42 --limit 2 --epochs 20   # kratka proba
    python loso_seedovi.py --model ststnet --datasets samm casme2 smic  # drugi model (STSTNet)

Prekinut posao nastavlja se istom naredbom; gotove iteracije se preskaču.

--------------------------------------------------------------------------------
Napomena o --chunk
--------------------------------------------------------------------------------
Izvorni postupak u svakoj epohi radi jedan korak optimizatora na cijelom skupu za
treniranje (serija 256 > broj uzoraka). Uz --chunk N gradijent se računa po
dijelovima od N uzoraka i zbraja prije koraka (gubitak sa sumom / ukupan broj
uzoraka). Budući da HTNet nema BatchNorm ni dropout (dropout=0.), to je
matematički isti gradijent, samo uz manju potrošnju memorije. --chunk 0 radi
točno kao izvorni kod (jedan prolaz kroz cijelu seriju).

U log_samm.txt iteracije sa 127 i više uzoraka za treniranje trajale su ~4x dulje
(~640 s naspram ~150 s). --chunk 64 to vjerojatno uklanja; provjeri kratkom
probom (vidi SEEDOVI_UPUTE.md).
"""

import argparse
import builtins
import json
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.nn as nn

OVDJE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OVDJE)
from loso_htnet import (LR, REPO, postavi_sjeme, ucitaj_regije,  # noqa: E402
                        ucitaj_popis, podaci_iteracije)

IZLAZ = os.path.join(OVDJE, "rezultati_seedovi")
REGIJE = os.path.join(OVDJE, "rezultati_samm", "_regije.npz")  # svih 442 uzorka
SJEMENA = [42, 1, 2, 3, 4]


class STSTNet(nn.Module):
    """STSTNet (Liong i sur., 2019). Arhitektura prema službenoj PyTorch skripti autora
    (github.com/christy1206/STSTNet, main.py): tri paralelne konvolucije (3, 5 i 8 filtara),
    ReLU, BatchNorm, max-pool i dropout 0,5, zatim spajanje, avg-pool i jedan linearni sloj."""

    def __init__(self, in_channels=3, num_classes=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 3, kernel_size=3, padding=2)
        self.conv2 = nn.Conv2d(in_channels, 5, kernel_size=3, padding=2)
        self.conv3 = nn.Conv2d(in_channels, 8, kernel_size=3, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(3)
        self.bn2 = nn.BatchNorm2d(5)
        self.bn3 = nn.BatchNorm2d(8)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)
        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(5 * 5 * 16, num_classes)

    def forward(self, x):
        grane = []
        for conv, bn in ((self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)):
            grane.append(self.dropout(self.maxpool(bn(self.relu(conv(x))))))
        x = self.avgpool(torch.cat(grane, 1))
        return self.fc(x.view(x.size(0), -1))


def napravi_model(uredaj, naziv="htnet"):
    if naziv == "ststnet":
        return STSTNet().to(uredaj)
    from Model import HTNet
    return HTNet(image_size=28, patch_size=7, dim=256, heads=3, num_hierarchies=3,
                 block_repeats=(2, 2, 10), num_classes=3).to(uredaj)


def ucitaj_cijela_lica(stavke):
    """Ulaz za STSTNet: cijela slika 28x28x3 (u, v, optičko naprezanje) iz mape
    datasets/STSNet_whole_norm_u_v_os repozitorija HTNet. Iz istih slika HTNet izrezuje
    svoje četiri regije. Čita se kao u službenoj skripti STSTNet-a (cv2.imread)."""
    import cv2
    mapa = os.path.join(REPO, "datasets", "STSNet_whole_norm_u_v_os")
    slike = {}
    for kljuc, _, _ in stavke:
        slika = cv2.imread(os.path.join(mapa, kljuc))
        if slika is None or slika.shape != (28, 28, 3):
            raise SystemExit(f"ne mogu učitati {kljuc!r} iz {mapa}")
        slike[kljuc] = slika
    return slike


def podaci(sudionik, ulazi, stavke):
    """LOSO podjela nad rječnikom {ključ: slika 28x28x3}."""
    tr, te = ([], [], []), ([], [], [])
    for kljuc, sud, oznaka in stavke:
        cilj = te if sud == sudionik else tr
        cilj[0].append(oznaka)
        cilj[1].append(ulazi[kljuc])
        cilj[2].append(kljuc)
    return tr, te


def korak(model, opt, X, Y, chunk):
    """Jedan korak optimizatora na cijelom skupu za treniranje. Vraća srednji gubitak."""
    model.train()
    opt.zero_grad(set_to_none=True)
    n = X.shape[0]
    if chunk <= 0 or chunk >= n:
        gubitak = nn.functional.cross_entropy(model(X), Y)
        gubitak.backward()
        vrijednost = gubitak.item()
    else:
        vrijednost = 0.0
        for i in range(0, n, chunk):
            dio = nn.functional.cross_entropy(model(X[i:i + chunk]), Y[i:i + chunk],
                                              reduction="sum") / n
            dio.backward()
            vrijednost += dio.item()
    opt.step()
    return vrijednost


def jedna_iteracija(sudionik, regije, stavke, sjeme, args, uredaj):
    if args.model == "ststnet":
        (y_tr, x_tr, _), (y_te, x_te, imena_te) = podaci(sudionik, regije, stavke)
    else:
        (y_tr, x_tr, _), (y_te, x_te, imena_te) = podaci_iteracije(sudionik, regije, stavke)

    postavi_sjeme(sjeme)
    model = napravi_model(uredaj, args.model)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    # isti zapis ulaza kao u loso_htnet.py: sirove vrijednosti, NCHW
    X_tr = torch.Tensor(np.array(x_tr)).permute(0, 3, 1, 2).contiguous().to(uredaj)
    Y_tr = torch.Tensor(y_tr).to(dtype=torch.long).to(uredaj)
    X_te = torch.Tensor(np.array(x_te)).permute(0, 3, 1, 2).contiguous().to(uredaj)

    # izvorni kod miješa redoslijed (DataLoader shuffle=True); uz jednu seriju to ne
    # mijenja gradijent, ali zadržavamo miješanje zbog istog trošenja generatora
    logiti = np.zeros((args.epochs, len(y_te), 3), dtype=np.float32)
    gubici = np.zeros(args.epochs, dtype=np.float32)
    t0 = time.perf_counter()
    for e in range(args.epochs):
        perm = torch.randperm(X_tr.shape[0]).to(uredaj)
        gubici[e] = korak(model, opt, X_tr[perm], Y_tr[perm], args.chunk)
        model.eval()
        with torch.no_grad():
            logiti[e] = model(X_te).float().cpu().numpy()
    sekundi = time.perf_counter() - t0

    y = np.asarray(y_te, dtype=np.int64)
    return dict(
        sudionik=np.array(sudionik),
        imena=np.array(imena_te),
        istina=y,
        logiti=logiti,
        gubitak_treniranja=gubici,
        n_train=np.array(len(y_tr)),
        sjeme=np.array(sjeme),
        sekundi=np.array(round(sekundi, 1)),
    )


def opis_okruzenja(uredaj, args):
    return dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        uredaj=(torch.cuda.get_device_name(0) if uredaj.type == "cuda" else platform.processor()),
        python=platform.python_version(),
        epoha=args.epochs, chunk=args.chunk, lr=LR,
        model=("STSTNet (službena PyTorch arhitektura), ulaz: cijelo lice 28x28x3"
               if args.model == "ststnet" else
               "HTNet(image_size=28, patch_size=7, dim=256, heads=3, num_hierarchies=3, "
               "block_repeats=(2,2,10), num_classes=3)"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["samm"],
                    choices=["samm", "casme2", "smic"])
    ap.add_argument("--model", default="htnet", choices=["htnet", "ststnet"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SJEMENA)
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--chunk", type=int, default=64,
                    help="veličina dijela za zbrajanje gradijenta; 0 = cijela serija odjednom")
    ap.add_argument("--limit", type=int, default=None, help="samo prvih N iteracija (proba)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--regije", default=REGIJE)
    args = ap.parse_args()
    if args.out is None:
        args.out = IZLAZ if args.model == "htnet" else f"{IZLAZ}_{args.model}"
    if args.model == "ststnet":
        args.chunk = 0  # BatchNorm i dropout: gradijent se mora računati na cijeloj seriji

    sys.path.insert(0, REPO)
    os.makedirs(args.out, exist_ok=True)
    dnevnik = open(os.path.join(args.out, "_log.txt"), "a", encoding="utf-8")

    def print(*a, **k):  # ispis na zaslon i u rezultati_seedovi/_log.txt
        k.pop("flush", None)
        tekst = " ".join(str(x) for x in a)
        builtins.print(tekst, flush=True, **k)
        dnevnik.write(tekst + "\n")
        dnevnik.flush()

    uredaj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    okr = opis_okruzenja(uredaj, args)
    print(f"\n=== početak {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    print(f"repozitorij : {REPO}")
    print(f"izlaz       : {args.out}")
    print(f"uređaj      : {uredaj} ({okr['uredaj']}) | torch {okr['torch']}")
    print(f"model       : {args.model}")
    print(f"postavke    : {args.epochs} epoha, chunk {args.chunk}, lr {LR}")
    print(f"baze        : {', '.join(args.datasets)} | sjemena: {args.seeds}\n")

    if args.model == "ststnet":
        regije = ucitaj_cijela_lica(ucitaj_popis("3db"))
    else:
        regije = ucitaj_regije(args.regije)

    # popis svih poslova unaprijed, radi procjene preostalog vremena
    poslovi = []
    for baza in args.datasets:
        stavke = ucitaj_popis(baza)
        sudionici = sorted({s for _, s, _ in stavke})
        if args.limit:
            sudionici = sudionici[:args.limit]
        for sjeme in args.seeds:
            mapa = os.path.join(args.out, baza, f"seed{sjeme:02d}")
            os.makedirs(mapa, exist_ok=True)
            info = os.path.join(mapa, "_okruzenje.json")
            if not os.path.exists(info):
                json.dump(okr, open(info, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            for sud in sudionici:
                poslovi.append((baza, stavke, sjeme, sud, os.path.join(mapa, f"{sud}.npz")))

    preostali = [p for p in poslovi if not os.path.exists(p[4])]
    print(f"iteracija ukupno {len(poslovi)}, gotovo {len(poslovi) - len(preostali)}, "
          f"preostalo {len(preostali)}\n")

    t_uk, odradeno = time.perf_counter(), 0
    for baza, stavke, sjeme, sud, put in preostali:
        r = jedna_iteracija(sud, regije, stavke, sjeme, args, uredaj)
        privremeno = put[:-4] + ".tmp.npz"
        np.savez_compressed(privremeno, **r)
        os.replace(privremeno, put)  # spremi pa preimenuj: nema polovičnih datoteka
        odradeno += 1
        proteklo = time.perf_counter() - t_uk
        ostatak = proteklo / odradeno * (len(preostali) - odradeno)
        y, zad = r["istina"], r["logiti"][-1].argmax(1)
        print(f"[{odradeno:>4}/{len(preostali)}] {baza:<6} seed {sjeme:>2} {sud:<8} "
              f"{float(r['sekundi']):>6.1f} s  test {len(y):>2}  "
              f"završna toč. {(zad == y).mean():.3f}  preostalo ~{ostatak / 3600:.1f} h",
              flush=True)

    print("\nGotovo. Analiza: python analiza_seedovi.py"
          + ("" if args.model == "htnet" else f" --model {args.model}"))


if __name__ == "__main__":
    main()
