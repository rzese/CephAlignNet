"""
Legge il CSV prodotto da predici_e_salva.py (landmark GT/predetti in mm,
gia' calcolati) e ne ricava TUTTI i report — MRE/SDR su tutti i landmark,
sui 19 classici (letteratura ISBI), sui 10 CeLDA, sullo split ISBI
ufficiale Test1/Test2, e l'errore sulle misure cliniche — senza mai
toccare il modello.

Uso:
    python analizza_predizioni.py --csv risultati/predizioni_v1.csv
"""
import argparse

import numpy as np
import pandas as pd

from src.cephalometric_measures import compute_measures, MEASURE_NAMES, MEASURE_UNITS

SDR_SOGLIE_MM = [2.0, 2.5, 3.0, 4.0]
LANDMARK_19_CLASSICI = set(range(19))
LANDMARK_10_CELDA = {0, 1, 4, 10, 25, 24, 19, 20, 17, 21}  # A,ANS,N,S,Sn,Pog`,UIT,UIA,LIT,LIA
NUM_LANDMARKS = 26


def mre_sdr(df_valido):
    err = df_valido["err"].values
    if len(err) == 0:
        return None
    return dict(n=len(err), mre=float(np.mean(err)),
                sdr={s: float(np.mean(err < s) * 100) for s in SDR_SOGLIE_MM})


def stampa_mre_sdr(titolo, stats):
    print(f"\n{'='*55}\n{titolo}\n{'='*55}")
    if stats is None:
        print("nessun campione")
        return
    print(f"n={stats['n']} | MRE={stats['mre']:.2f}mm")
    for s, v in stats["sdr"].items():
        print(f"  SDR@{s}mm: {v:.1f}%")


def report_landmark(df):
    df = df.copy()
    df["err"] = np.sqrt((df["gt_x"] - df["pred_x"]) ** 2 + (df["gt_y"] - df["pred_y"]) ** 2)
    valido = df[df["valido"] == 1]

    stampa_mre_sdr("TUTTI I 26 LANDMARK", mre_sdr(valido))
    stampa_mre_sdr("19 LANDMARK CLASSICI (confronto letteratura ISBI)",
                    mre_sdr(valido[valido["landmark_idx"].isin(LANDMARK_19_CLASSICI)]))
    stampa_mre_sdr("10 LANDMARK CeLDA (confronto letteratura CeLDA)",
                    mre_sdr(valido[valido["landmark_idx"].isin(LANDMARK_10_CELDA)]))

    print(f"\n{'='*55}\nPER LANDMARK\n{'='*55}")
    for nome, g in valido.groupby("landmark_nome"):
        print(f"  {nome:<6} MRE={g['err'].mean():>5.2f}mm  (n={len(g)})")

    for sorgente in ["isbi_test1", "isbi_test2"]:
        sub = valido[(valido["sorgente"] == sorgente) & (valido["landmark_idx"].isin(LANDMARK_19_CLASSICI))]
        n_campioni = sub["campione"].nunique()
        stampa_mre_sdr(f"{sorgente} UFFICIALE (n immagini={n_campioni}, 19 landmark)", mre_sdr(sub))


def calcola_risultati_misure(df):
    """Per ogni campione, ricostruisce gli array (26,2) di GT e predetto e
    calcola tutte le misure cliniche su entrambi. Ritorna {nome_misura:
    [(gt, pred), ...]} su ogni campione dove la misura e' calcolabile."""
    risultati = {m: [] for m in MEASURE_NAMES}
    for campione, g in df.groupby("campione"):
        g = g.sort_values("landmark_idx")
        idxs = g["landmark_idx"].values
        gt = np.zeros((NUM_LANDMARKS, 2)); pred = np.zeros((NUM_LANDMARKS, 2)); mask = np.zeros(NUM_LANDMARKS)
        gt[idxs] = g[["gt_x", "gt_y"]].values
        pred[idxs] = g[["pred_x", "pred_y"]].values
        mask[idxs] = g["valido"].values
        misure_gt = compute_measures(gt, mask)
        misure_pred = compute_measures(pred, mask)
        for name in MEASURE_NAMES:
            gv, pv = misure_gt.get(name), misure_pred.get(name)
            if gv is not None and pv is not None:
                risultati[name].append((gv, pv))
    return risultati


def report_misure_cliniche(risultati):
    print(f"\n{'='*78}\nMISURE CLINICHE — GT vs predetto\n{'='*78}")
    print(f"{'Misura':<32}{'n':>5}{'ME':>9}{'MAE':>9}{'RMSE':>9}{'SD':>9}{'r':>8}")
    print("-" * 78)
    for name in MEASURE_NAMES:
        coppie = risultati[name]
        u = "°" if MEASURE_UNITS[name] == "deg" else "mm"
        if not coppie:
            print(f"{name:<32}{'—':>5}  nessun campione valido")
            continue
        gt = np.array([g for g, p in coppie]); pred = np.array([p for g, p in coppie])
        err = pred - gt
        r = np.corrcoef(gt, pred)[0, 1] if len(err) > 1 and np.std(gt) > 1e-9 else float("nan")
        print(f"{name:<32}{len(err):>5}{np.mean(err):>7.2f}{u:<2}{np.mean(np.abs(err)):>7.2f}{u:<2}"
              f"{np.sqrt(np.mean(err**2)):>7.2f}{u:<2}{np.std(err):>7.2f}{u:<2}{r:>8.3f}")


# Tolleranza clinica (± valore "normale" di riferimento) per ciascuna
# misura, dal tracciato cefalometrico standard del software della clinica
# (lista fornita dall'utente). Non e' un'ampiezza qualsiasi: e' la
# variazione che i clinici stessi considerano "nella norma" per quella
# misura — usarla come soglia risponde direttamente alla domanda di R1
# ("show that localization error doesn't change final clinical
# diagnosis"). WITS non e' in elenco: non calcolabile con i 26 landmark
# di questo progetto (serve il piano occlusale).
TOLLERANZA_CLINICA = {
    "SNA": 3.5,
    "SNB": 3.5,
    "ANB": 2.5,
    "SN-Pg": 3.5,
    "AN-Pg": 2.5,
    "SN-PP (S-N/ANS-PNS)": 3.0,
    "SN-MP (S-N/Go-Gn, piano mandibolare)": 2.5,
    "PP-MP (ANS-PNS/Go-Gn)": 6.0,
    "U1-PP (U1/ANS-PNS)": 6.0,
    "L1-MP (L1/Go-Gn, IMPA)": 7.0,
    "U1-L1 (interincisale)": 6.0,
    "L1-APg (distanza)": 2.0,
}


def report_tolleranza_clinica(risultati):
    """Per ogni misura con una tolleranza clinica nota, calcola la
    percentuale di campioni in cui l'errore introdotto dalla rete
    (|pred-gt|) resta DENTRO quella tolleranza — cioe' entro la
    variazione che i clinici stessi considerano normale per quella
    misura, non una soglia arbitraria in mm/gradi."""
    print(f"\n{'='*78}\nQUANTO L'ERRORE DI LOCALIZZAZIONE RESTA DENTRO LA TOLLERANZA CLINICA\n{'='*78}")
    print(f"{'Misura':<40}{'tolleranza':>12}{'n':>6}{'% entro tolleranza':>22}")
    print("-" * 80)
    for name, tau in TOLLERANZA_CLINICA.items():
        coppie = risultati.get(name, [])
        u = "°" if MEASURE_UNITS[name] == "deg" else "mm"
        if not coppie:
            print(f"{name:<40}{'±'+str(tau)+u:>12}{'—':>6}  nessun campione valido")
            continue
        err = np.array([abs(p - g) for g, p in coppie])
        pct = float(np.mean(err <= tau) * 100)
        print(f"{name:<40}{'±'+str(tau)+u:>12}{len(err):>6}{pct:>21.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    print(f"Caricato {args.csv}: {df['campione'].nunique()} campioni, "
          f"composizione: {dict(df.drop_duplicates('campione')['sorgente'].value_counts())}")

    report_landmark(df)
    risultati = calcola_risultati_misure(df)
    report_misure_cliniche(risultati)
    report_tolleranza_clinica(risultati)


if __name__ == "__main__":
    main()
