# Načini odabira epohe — HTNet, LOSO po bazi

Srednja vrijednost ± std preko sjemena. ‡ = odabir uz uvid u ispitne podatke.

## SAMM — 133 uzoraka, 28 iteracija, sjemena [1, 2, 3, 4, 42]

| Način | Epoha | UF1 | UAR | Točnost |
|---|---|---|---|---|
| Završna epoha | 800 | 0.478 ± 0.047 | 0.463 ± 0.037 | 0.677 ± 0.039 |
| Prosjek zadnjih 100 epoha | 701-800 | 0.478 ± 0.047 | 0.463 ± 0.037 | 0.677 ± 0.039 |
| Fiksna epoha s baze CASME II | 91 | 0.439 ± 0.119 | 0.426 ± 0.106 | 0.638 ± 0.094 |
| Jedna epoha, najbolja na testu ‡ | 81–728 (po sjemenu) | 0.557 ± 0.023 | 0.536 ± 0.021 | 0.705 ± 0.019 |
| Najbolja ispitna epoha po iteraciji (izvorni kod) ‡ | po iteraciji | 0.793 ± 0.023 | 0.756 ± 0.025 | 0.868 ± 0.010 |
| Objavljeno (HTNet, trenirano na 3DB) | — | 0.8131 | 0.8124 | — |

Fiksna epoha za SAMM = vrh srednje krivulje UF1 na CASME II (epoha 91).

Vrh srednje krivulje UF1 na SAMM: epoha 127, UF1 0.524 (uvid u test).

## CASME II — 145 uzoraka, 24 iteracija, sjemena [1, 2, 3, 4, 42]

| Način | Epoha | UF1 | UAR | Točnost |
|---|---|---|---|---|
| Završna epoha | 800 | 0.808 ± 0.022 | 0.800 ± 0.028 | 0.832 ± 0.019 |
| Prosjek zadnjih 100 epoha | 701-800 | 0.808 ± 0.022 | 0.800 ± 0.028 | 0.832 ± 0.019 |
| Fiksna epoha s baze SAMM | 127 | 0.807 ± 0.026 | 0.799 ± 0.024 | 0.828 ± 0.026 |
| Jedna epoha, najbolja na testu ‡ | 71–505 (po sjemenu) | 0.832 ± 0.016 | 0.826 ± 0.021 | 0.851 ± 0.014 |
| Najbolja ispitna epoha po iteraciji (izvorni kod) ‡ | po iteraciji | 0.927 ± 0.018 | 0.920 ± 0.020 | 0.938 ± 0.016 |
| Objavljeno (HTNet, trenirano na 3DB) | — | 0.9532 | 0.9516 | — |

Fiksna epoha za CASME II = vrh srednje krivulje UF1 na SAMM (epoha 127).

Vrh srednje krivulje UF1 na CASME II: epoha 91, UF1 0.811 (uvid u test).

## SMIC — 164 uzoraka, 16 iteracija, sjemena [1, 2, 3, 4, 42]

| Način | Epoha | UF1 | UAR | Točnost |
|---|---|---|---|---|
| Završna epoha | 800 | 0.589 ± 0.030 | 0.595 ± 0.031 | 0.594 ± 0.029 |
| Prosjek zadnjih 100 epoha | 701-800 | 0.589 ± 0.030 | 0.595 ± 0.031 | 0.594 ± 0.029 |
| Fiksna epoha s baze CASME II | 91 | 0.528 ± 0.026 | 0.534 ± 0.027 | 0.530 ± 0.024 |
| Jedna epoha, najbolja na testu ‡ | 83–363 (po sjemenu) | 0.626 ± 0.011 | 0.633 ± 0.012 | 0.630 ± 0.011 |
| Najbolja ispitna epoha po iteraciji (izvorni kod) ‡ | po iteraciji | 0.770 ± 0.013 | 0.767 ± 0.017 | 0.776 ± 0.009 |
| Objavljeno (HTNet, trenirano na 3DB) | — | 0.8049 | 0.7905 | — |

Fiksna epoha za SMIC = vrh srednje krivulje UF1 na CASME II (epoha 91).

Vrh srednje krivulje UF1 na SMIC: epoha 126, UF1 0.602 (uvid u test).
