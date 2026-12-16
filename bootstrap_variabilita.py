"""
Analisi di variabilita' via bootstrap resampling del test set gia' salvato
(nessuna nuova inferenza, nessun riaddestramento): ricampiona i CASI
(non i singoli landmark) con sostituzione migliaia di volte, ricalcolando
MRE/SDR e le misure cliniche ad ogni iterazione, per stimare quanto i
numeri riportati nel paper sarebbero cambiati con un test set leggermente
diverso. Non sostituisce una vera cross-validation (richiederebbe
riaddestrare il modello con split diversi), ma quantifica la variabilita'
dovuta al campionamento del test set con il modello attuale.

Uso:
    python bootstrap_variabilita.py --csv risultati/predizioni_v1.csv [--n-boot 2000]
"""
import argparse

import numpy as np
import pandas as pd

from src.cephalometric_measures import compute_measures, MEASURE_NAMES, MEASURE_UNITS
from analizza_predizioni import TOLLERANZA_CLINICA, LANDMARK_19_CLASSICI, LANDMARK_10_CELDA

NUM_LANDMARKS = 26
SDR_SOGLIA_MM = 2.0


def prepara_per_caso(df):
    """Per ogni campione: (errori_landmark[26] o None, {misura: (gt,pred)})."""
    per_caso = []
    for campione, g in df.groupby("campione"):
        g = g.sort_values("landmark_idx")
        idxs = g["landmark_idx"].values
        gt = np.zeros((NUM_LANDMARKS, 2)); pred = np.zeros((NUM_LANDMARKS, 2)); mask = np.zeros(NUM_LANDMARKS)
        gt[idxs] = g[["gt_x", "gt_y"]].values
        pred[idxs] = g[["pred_x", "pred_y"]].values
        mask[idxs] = g["valido"].values

        errori = np.full(NUM_LANDMARKS, np.nan)
        valid_idx = idxs[g["valido"].values == 1]
        err_vals = np.sqrt(((gt[valid_idx] - pred[valid_idx]) ** 2).sum(axis=1))
        errori[valid_idx] = err_vals

        misure_gt = compute_measures(gt, mask)
        misure_pred = compute_measures(pred, mask)
        misure = {}
        for name in MEASURE_NAMES:
            gv, pv = misure_gt.get(name), misure_pred.get(name)
            if gv is not None and pv is not None:
                misure[name] = (gv, pv)

        per_caso.append(dict(errori=errori, misure=misure))
    return per_caso


def mre_sdr_da_subset(errori_stack, indici):
    """errori_stack: (n_casi_ricampionati, 26) con NaN dove non valido."""
    pool = errori_stack[:, list(indici)]
    pool = pool[~np.isnan(pool)]
    if len(pool) == 0:
        return np.nan, np.nan
    return float(np.mean(pool)), float(np.mean(pool < SDR_SOGLIA_MM) * 100)


def bootstrap(per_caso, n_boot, seed=42):
    rng = np.random.default_rng(seed)
    n = len(per_caso)
    errori_tutti = np.stack([c["errori"] for c in per_caso])  # (n,26)

    risultati = {
        "mre_26": [], "sdr_26": [],
        "mre_19": [], "sdr_19": [],
        "mre_10": [], "sdr_10": [],
    }
    tolleranza_iter = {name: [] for name in TOLLERANZA_CLINICA}

    for _ in range(n_boot):
        idx_camp = rng.integers(0, n, size=n)
        errori_boot = errori_tutti[idx_camp]

        mre, sdr = mre_sdr_da_subset(errori_boot, range(26))
        risultati["mre_26"].append(mre); risultati["sdr_26"].append(sdr)
        mre, sdr = mre_sdr_da_subset(errori_boot, LANDMARK_19_CLASSICI)
        risultati["mre_19"].append(mre); risultati["sdr_19"].append(sdr)
        mre, sdr = mre_sdr_da_subset(errori_boot, LANDMARK_10_CELDA)
        risultati["mre_10"].append(mre); risultati["sdr_10"].append(sdr)

        for name, tau in TOLLERANZA_CLINICA.items():
            errs = []
            for i in idx_camp:
                coppia = per_caso[i]["misure"].get(name)
                if coppia is not None:
                    errs.append(abs(coppia[1] - coppia[0]))
            if errs:
                tolleranza_iter[name].append(float(np.mean(np.array(errs) <= tau) * 100))

    return risultati, tolleranza_iter


def stampa_ci(nome, valori, unita=""):
    v = np.array([x for x in valori if not np.isnan(x)])
    if len(v) == 0:
        print(f"{nome:<45} n/d")
        return
    lo, med, hi = np.percentile(v, [2.5, 50, 97.5])
    print(f"{nome:<45} {med:>6.2f}{unita}  (IC95%: {lo:.2f}-{hi:.2f}{unita})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    n_casi = df["campione"].nunique()
    print(f"Caricato {args.csv}: {n_casi} campioni | bootstrap: {args.n_boot} iterazioni")

    per_caso = prepara_per_caso(df)
    risultati, tolleranza_iter = bootstrap(per_caso, args.n_boot)

    print(f"\n{'='*70}\nVARIABILITA' (bootstrap sul test set, {args.n_boot} ricampionamenti)\n{'='*70}")
    stampa_ci("MRE 26 landmark (mm)", risultati["mre_26"], "mm")
    stampa_ci("SDR@2mm 26 landmark (%)", risultati["sdr_26"], "%")
    stampa_ci("MRE 19 landmark (mm)", risultati["mre_19"], "mm")
    stampa_ci("SDR@2mm 19 landmark (%)", risultati["sdr_19"], "%")
    stampa_ci("MRE 10 landmark CeLDA (mm)", risultati["mre_10"], "mm")
    stampa_ci("SDR@2mm 10 landmark CeLDA (%)", risultati["sdr_10"], "%")

    print(f"\n{'='*70}\n% entro normative range — IC95% bootstrap\n{'='*70}")
    for name in TOLLERANZA_CLINICA:
        stampa_ci(name, tolleranza_iter[name], "%")


if __name__ == "__main__":
    main()
