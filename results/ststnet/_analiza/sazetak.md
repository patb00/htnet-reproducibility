# Načini odabira epohe — STSTNet, LOSO po bazi

Srednja vrijednost ± std preko sjemena. ‡ = odabir uz uvid u ispitne podatke.

## SAMM — 133 uzoraka, 28 iteracija, sjemena [1, 2, 3, 4, 42]

| Način | Epoha | UF1 | UAR | Točnost |
|---|---|---|---|---|
| Završna epoha (izvorni kod STSTNet-a) | 800 | 0.430 ± 0.054 | 0.420 ± 0.040 | 0.683 ± 0.021 |
| Prosjek zadnjih 100 epoha | 701-800 | 0.416 ± 0.061 | 0.410 ± 0.044 | 0.681 ± 0.022 |
| Fiksna epoha s baze CASME II | 792 | 0.430 ± 0.054 | 0.420 ± 0.040 | 0.683 ± 0.021 |
| Jedna epoha, najbolja na testu ‡ | 699–790 (po sjemenu) | 0.436 ± 0.056 | 0.424 ± 0.040 | 0.687 ± 0.020 |
| Najbolja ispitna epoha po iteraciji (pravilo iz koda HTNet-a) ‡ | po iteraciji | 0.583 ± 0.042 | 0.553 ± 0.040 | 0.776 ± 0.013 |
| Objavljeno (STSTNet, trenirano na 3DB) | — | 0.6588 | 0.6810 | — |

Fiksna epoha za SAMM = vrh srednje krivulje UF1 na CASME II (epoha 792).

Vrh srednje krivulje UF1 na SAMM: epoha 790, UF1 0.434 (uvid u test).

## CASME II — 145 uzoraka, 24 iteracija, sjemena [1, 2, 3, 4, 42]

| Način | Epoha | UF1 | UAR | Točnost |
|---|---|---|---|---|
| Završna epoha (izvorni kod STSTNet-a) | 800 | 0.799 ± 0.039 | 0.789 ± 0.045 | 0.823 ± 0.027 |
| Prosjek zadnjih 100 epoha | 701-800 | 0.788 ± 0.062 | 0.779 ± 0.072 | 0.815 ± 0.041 |
| Fiksna epoha s baze SAMM | 790 | 0.796 ± 0.042 | 0.786 ± 0.049 | 0.821 ± 0.028 |
| Jedna epoha, najbolja na testu ‡ | 689–792 (po sjemenu) | 0.804 ± 0.042 | 0.795 ± 0.049 | 0.828 ± 0.029 |
| Najbolja ispitna epoha po iteraciji (pravilo iz koda HTNet-a) ‡ | po iteraciji | 0.850 ± 0.036 | 0.823 ± 0.035 | 0.874 ± 0.027 |
| Objavljeno (STSTNet, trenirano na 3DB) | — | 0.8382 | 0.8686 | — |

Fiksna epoha za CASME II = vrh srednje krivulje UF1 na SAMM (epoha 790).

Vrh srednje krivulje UF1 na CASME II: epoha 792, UF1 0.799 (uvid u test).

## SMIC — 164 uzoraka, 16 iteracija, sjemena [1, 2, 3, 4, 42]

| Način | Epoha | UF1 | UAR | Točnost |
|---|---|---|---|---|
| Završna epoha (izvorni kod STSTNet-a) | 800 | 0.604 ± 0.052 | 0.606 ± 0.052 | 0.604 ± 0.050 |
| Prosjek zadnjih 100 epoha | 701-800 | 0.600 ± 0.046 | 0.602 ± 0.046 | 0.599 ± 0.044 |
| Fiksna epoha s baze CASME II | 792 | 0.606 ± 0.050 | 0.608 ± 0.050 | 0.605 ± 0.049 |
| Jedna epoha, najbolja na testu ‡ | 284–800 (po sjemenu) | 0.613 ± 0.044 | 0.615 ± 0.044 | 0.612 ± 0.042 |
| Najbolja ispitna epoha po iteraciji (pravilo iz koda HTNet-a) ‡ | po iteraciji | 0.692 ± 0.019 | 0.695 ± 0.019 | 0.693 ± 0.016 |
| Objavljeno (STSTNet, trenirano na 3DB) | — | 0.6801 | 0.7013 | — |

Fiksna epoha za SMIC = vrh srednje krivulje UF1 na CASME II (epoha 792).

Vrh srednje krivulje UF1 na SMIC: epoha 792, UF1 0.606 (uvid u test).
