#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analiza_seedovi.py — načini odabira epohe na rezultatima skripte loso_seedovi.py

Za svaku bazu i svako sjeme računa objedinjene UF1, UAR i točnost (TP/FP/FN
skupljeni kroz sve iteracije, kao mer_eval.LOSOAccumulator) za ove načine:

  zavrsna              predikcije iz zadnje epohe                       [bez odabira]
  prosjek_zadnjih_N    prosjek softmaxa zadnjih N epoha                  [bez odabira]
  fiksna_<baza>        jedna epoha za sve iteracije, odabrana na DRUGOJ
                       bazi (vrh srednje krivulje UF1 te baze)           [bez uvida u test]
  fiksna_<E>           zadana epoha (--fixed), npr. 100                  [ovisi o podrijetlu E]
  globalna_ispitna     jedna epoha za sve iteracije, ona s najvećim
                       objedinjenim UF1 na testu                         [uvid u test, gornja granica]
  najbolja_ispitna     po iteraciji zadnja epoha s najvećom ispitnom
                       točnošću (izvorni kod, main_HTNet.py)             [uvid u test]

Ispisuje srednju vrijednost ± std po sjemenima i sprema:
  rezultati_seedovi/_analiza/sazetak.md         tablica za rad
  rezultati_seedovi/_analiza/po_sjemenu.csv     svaka baza × sjeme × način
  rezultati_seedovi/_analiza/krivulje_<baza>.csv  UF1/UAR po epohi (srednje, std)
  rezultati_seedovi/_analiza/krivulje.png/.pdf  graf za rad

Pokretanje:
    python analiza_seedovi.py
    python analiza_seedovi.py --fixed 100 --tail 100
    python analiza_seedovi.py --model ststnet
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

OVDJE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OVDJE)
from mer_eval import LOSOAccumulator  # noqa: E402

IZLAZ = os.path.join(OVDJE, "rezultati_seedovi")
OBJAVLJENO = {  # UF1, UAR iz izvornih radova (trenirano na kombiniranoj bazi 3DB)
    "htnet": {"samm": (0.8131, 0.8124), "casme2": (0.9532, 0.9516), "smic": (0.8049, 0.7905)},
    "ststnet": {"samm": (0.6588, 0.6810), "casme2": (0.8382, 0.8686), "smic": (0.6801, 0.7013)},
}
NAZIV_MODELA = {"htnet": "HTNet", "ststnet": "STSTNet"}
IMENA = {"samm": "SAMM", "casme2": "CASME II", "smic": "SMIC"}
# zadana baza s koje se prenosi epoha (bez uvida u ispitne podatke ciljne baze)
PRIJENOS = {"samm": "casme2", "casme2": "samm", "smic": "casme2"}


# ----------------------------------------------------------------- učitavanje
def ucitaj(mapa_baze):
    """{sjeme: [iteracija, ...]} — samo potpuna sjemena (sve iteracije gotove)."""
    po_sjemenu = {}
    for mapa in sorted(glob.glob(os.path.join(mapa_baze, "seed*"))):
        iteracije = []
        for put in sorted(glob.glob(os.path.join(mapa, "*.npz"))):
            if put.endswith(".tmp.npz"):
                continue
            d = np.load(put, allow_pickle=False)
            iteracije.append(dict(sud=str(d["sudionik"]), y=d["istina"].astype(int),
                                  logiti=d["logiti"]))
        if iteracije:
            po_sjemenu[int(os.path.basename(mapa)[4:])] = iteracije
    if not po_sjemenu:
        return {}
    najvise = max(len(v) for v in po_sjemenu.values())
    nepotpuna = [s for s, v in po_sjemenu.items() if len(v) < najvise]
    for s in nepotpuna:
        print(f"  ! {os.path.basename(mapa_baze)} sjeme {s}: {len(po_sjemenu[s])}/{najvise} "
              "iteracija, preskačem dok ne završi")
        del po_sjemenu[s]
    return po_sjemenu


# ----------------------------------------------------------------- mjere
def mjere(iteracije, predikcije):
    """Objedinjene mjere preko mer_eval.LOSOAccumulator (ista definicija kao u radu)."""
    acc = LOSOAccumulator()
    for it, p in zip(iteracije, predikcije):
        acc.add_fold(it["sud"], it["y"], p)
    r = acc.result()
    return r.uf1, r.uar, r.accuracy


def krivulje(iteracije):
    """UF1, UAR i točnost po epohi, objedinjeno kroz sve iteracije (vektorizirano)."""
    y = np.concatenate([it["y"] for it in iteracije])                       # (N,)
    P = np.concatenate([it["logiti"].argmax(2) for it in iteracije], 1)      # (E, N)
    f1, rec = [], []
    for k in range(3):
        tp = ((P == k) & (y == k)).sum(1)
        fp = ((P == k) & (y != k)).sum(1)
        fn = ((P != k) & (y == k)).sum(1)
        nazivnik = 2 * tp + fp + fn
        f1.append(np.where(nazivnik > 0, 2 * tp / np.maximum(nazivnik, 1), 0.0))
        n_k = (y == k).sum()
        rec.append(tp / n_k if n_k else np.zeros(len(P)))
    return np.mean(f1, 0), np.mean(rec, 0), (P == y).mean(1)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


# ----------------------------------------------------------------- načini odabira
def nacini(iteracije, epoha_prijenos, fiksne, rep):
    """Vraća {naziv: (uf1, uar, toc, opis_epohe)} za jedno sjeme."""
    E = iteracije[0]["logiti"].shape[0]
    rez = {}

    pred = [it["logiti"][-1].argmax(1) for it in iteracije]
    rez["zavrsna"] = (*mjere(iteracije, pred), str(E))

    n = min(rep, E)
    pred = [softmax(it["logiti"][-n:]).mean(0).argmax(1) for it in iteracije]
    rez[f"prosjek_zadnjih_{n}"] = (*mjere(iteracije, pred), f"{E - n + 1}-{E}")

    for naziv, e in list(epoha_prijenos.items()) + [(str(f), f) for f in fiksne]:
        if e is None or not (1 <= e <= E):
            continue
        pred = [it["logiti"][e - 1].argmax(1) for it in iteracije]
        rez[f"fiksna_{naziv}"] = (*mjere(iteracije, pred), str(e))

    uf1_k, _, _ = krivulje(iteracije)
    e_glob = int(np.argmax(uf1_k)) + 1
    pred = [it["logiti"][e_glob - 1].argmax(1) for it in iteracije]
    rez["globalna_ispitna"] = (*mjere(iteracije, pred), str(e_glob))

    # izvorni kod: `if acc >= best_acc` -> zadnja epoha s najvećom točnošću
    pred, odabrane = [], []
    for it in iteracije:
        toc = (it["logiti"].argmax(2) == it["y"][None, :]).mean(1)
        e = len(toc) - 1 - int(np.argmax(toc[::-1]))
        odabrane.append(e + 1)
        pred.append(it["logiti"][e].argmax(1))
    rez["najbolja_ispitna"] = (*mjere(iteracije, pred),
                               f"po iteraciji, medijan {int(np.median(odabrane))}")
    return rez


OPISI = {
    "zavrsna": "Završna epoha",
    "prosjek_zadnjih": "Prosjek zadnjih {n} epoha",
    "fiksna_baza": "Fiksna epoha s baze {b}",
    "fiksna_broj": "Fiksna epoha {e}",
    "globalna_ispitna": "Jedna epoha, najbolja na testu ‡",
    "najbolja_ispitna": "Najbolja ispitna epoha po iteraciji (izvorni kod) ‡",
}


def opis(naziv):
    if naziv == "zavrsna":
        return OPISI["zavrsna"]
    if naziv.startswith("prosjek_zadnjih_"):
        return OPISI["prosjek_zadnjih"].format(n=naziv.rsplit("_", 1)[1])
    if naziv.startswith("fiksna_"):
        x = naziv[len("fiksna_"):]
        return (OPISI["fiksna_baza"].format(b=IMENA[x]) if x in IMENA
                else OPISI["fiksna_broj"].format(e=x))
    return OPISI.get(naziv, naziv)


# ----------------------------------------------------------------- glavno
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="htnet", choices=["htnet", "ststnet"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--fixed", nargs="*", type=int, default=[],
                    help="dodatne fiksne epohe, npr. --fixed 100")
    ap.add_argument("--tail", type=int, default=100, help="N za prosjek zadnjih N epoha")
    args = ap.parse_args()
    if args.out is None:
        args.out = IZLAZ if args.model == "htnet" else f"{IZLAZ}_{args.model}"
    ime = NAZIV_MODELA[args.model]
    if args.model == "ststnet":  # službena skripta STSTNet-a prijavljuje završnu epohu
        OPISI["zavrsna"] = "Završna epoha (izvorni kod STSTNet-a)"
        OPISI["najbolja_ispitna"] = "Najbolja ispitna epoha po iteraciji (pravilo iz koda HTNet-a) ‡"

    baze = [b for b in ("samm", "casme2", "smic") if os.path.isdir(os.path.join(args.out, b))]
    podaci = {b: ucitaj(os.path.join(args.out, b)) for b in baze}
    podaci = {b: v for b, v in podaci.items() if v}
    if not podaci:
        raise SystemExit(f"nema rezultata u {args.out}")

    analiza = os.path.join(args.out, "_analiza")
    os.makedirs(analiza, exist_ok=True)

    # srednje krivulje po bazi (prosjek preko sjemena) i vrh krivulje UF1
    srednje, vrh = {}, {}
    for b, po_sj in podaci.items():
        K = np.array([krivulje(it) for it in po_sj.values()])               # (S, 3, E)
        srednje[b] = (K.mean(0), K.std(0, ddof=1) if len(K) > 1 else np.zeros_like(K[0]))
        vrh[b] = int(np.argmax(srednje[b][0][0])) + 1
        with open(os.path.join(analiza, f"krivulje_{b}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoha", "uf1_srednje", "uf1_std", "uar_srednje", "uar_std",
                        "toc_srednje", "toc_std"])
            for e in range(K.shape[2]):
                w.writerow([e + 1] + [f"{srednje[b][i][j][e]:.4f}"
                                      for j in range(3) for i in (0, 1)])

    # provjera: vektorizirane krivulje = mer_eval (zadnja epoha prvog sjemena)
    for b, po_sj in podaci.items():
        it = next(iter(po_sj.values()))
        u, r, t = krivulje(it)
        ref = mjere(it, [x["logiti"][-1].argmax(1) for x in it])
        assert np.allclose([u[-1], r[-1], t[-1]], ref), (b, ref, u[-1], r[-1], t[-1])

    redovi, sazetak = [], {}
    for b, po_sj in podaci.items():
        izvor = PRIJENOS.get(b)
        prijenos = {izvor: vrh[izvor]} if izvor in vrh else {}
        for s, it in sorted(po_sj.items()):
            for naziv, (u, r, t, ep) in nacini(it, prijenos, args.fixed, args.tail).items():
                redovi.append([b, s, naziv, ep, f"{u:.4f}", f"{r:.4f}", f"{t:.4f}"])
                sazetak.setdefault((b, naziv), []).append((u, r, t))

    with open(os.path.join(analiza, "po_sjemenu.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["baza", "sjeme", "nacin", "epoha", "uf1", "uar", "tocnost"])
        w.writerows(redovi)

    def ms(v):
        v = np.asarray(v)
        return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"

    linije = [f"# Načini odabira epohe — {ime}, LOSO po bazi", "",
              "Srednja vrijednost ± std preko sjemena. ‡ = odabir uz uvid u ispitne podatke.", ""]
    for b, po_sj in podaci.items():
        n_uz = sum(len(x["y"]) for x in next(iter(po_sj.values())))
        n_it = len(next(iter(po_sj.values())))
        sj = sorted(po_sj)
        linije += [f"## {IMENA[b]} — {n_uz} uzoraka, {n_it} iteracija, sjemena {sj}", "",
                   "| Način | Epoha | UF1 | UAR | Točnost |", "|---|---|---|---|---|"]
        nazivi = [n for (bb, n) in sazetak if bb == b]
        for naziv in nazivi:
            v = np.array(sazetak[(b, naziv)])
            epohe = sorted({r[3] for r in redovi if r[0] == b and r[2] == naziv},
                           key=lambda x: int(x) if x.isdigit() else 0)
            if naziv == "najbolja_ispitna":
                ep = "po iteraciji"
            elif len(epohe) == 1:
                ep = epohe[0]
            else:
                ep = f"{epohe[0]}–{epohe[-1]} (po sjemenu)"
            linije.append(f"| {opis(naziv)} | {ep} | {ms(v[:, 0])} | {ms(v[:, 1])} | {ms(v[:, 2])} |")
        pu, pr = OBJAVLJENO[args.model][b]
        linije += [f"| Objavljeno ({ime}, trenirano na 3DB) | — | {pu:.4f} | {pr:.4f} | — |", ""]
        if PRIJENOS.get(b) in vrh:
            linije += [f"Fiksna epoha za {IMENA[b]} = vrh srednje krivulje UF1 na "
                       f"{IMENA[PRIJENOS[b]]} (epoha {vrh[PRIJENOS[b]]}).", ""]
        linije += [f"Vrh srednje krivulje UF1 na {IMENA[b]}: epoha {vrh[b]}, "
                   f"UF1 {srednje[b][0][0][vrh[b] - 1]:.3f} (uvid u test).", ""]

    tekst = "\n".join(linije)
    open(os.path.join(analiza, "sazetak.md"), "w", encoding="utf-8").write(tekst)
    print(tekst)

    nacrtaj(srednje, podaci, os.path.join(analiza, "krivulje.png"))
    print(f"\nSpremljeno u {analiza}")


def nacrtaj(srednje, podaci, put):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib nije instaliran, graf preskočen")
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)   # širina jednog stupca IEEE
    for b in srednje:
        m, s = srednje[b][0][0], srednje[b][1][0]
        e = np.arange(1, len(m) + 1)
        crta, = ax.plot(e, m, lw=1, label=f"{IMENA[b]} (n={len(podaci[b])})")
        ax.fill_between(e, m - s, m + s, alpha=0.2, color=crta.get_color(), lw=0)
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("Pooled UF1 (LOSO)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(put)
    fig.savefig(put[:-4] + ".pdf")  # vektorski, za LaTeX
    plt.close(fig)


if __name__ == "__main__":
    main()
