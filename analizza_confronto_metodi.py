"""
Legge il CSV prodotto da predici_confronto_metodi.py (GT/predetti per ogni
modello, con entrambe le conversioni mm "vecchia"/"nuova" e sia Stage1-only
che Stage1+2 gia' calcolati) e stampa MRE/SDR per ogni combinazione
modello x metodo x stage x sottoinsieme di landmark — senza mai toccare il
modello.

Uso:
    python analizza_confronto_metodi.py --csv risultati/confronto_v0_v1.csv
    python analizza_confronto_metodi.py --csv risultati/confronto_v0_v1.csv --per-landmark v0 nuovo
"""
import argparse

import numpy as np
import pandas as pd

SDR_SOGLIE_MM = [2.0, 2.5, 3.0, 4.0]
LANDMARK_19_CLASSICI = set(range(19))
LANDMARK_10_CELDA = {0, 1, 4, 10, 25, 24, 19, 20, 17, 21}  # A,ANS,N,S,Sn,Pog`,UIT,UIA,LIT,LIA

SUFFISSO = {"vecchio": "_old", "nuovo": "_new"}


def mre_sdr(d, suf, px="pred", py="pred"):
    """Errore radiale (mm) tra gt e la colonna pred*_{suf} richiesta, su un
    sottoinsieme df gia' filtrato a valido==1. MRE/SD sono rispettivamente
    media e deviazione standard dell'errore radiale per-landmark (non
    della media stessa)."""
    err = np.sqrt((d[f"gt_x{suf}"] - d[f"{px}_x{suf}"]) ** 2 +
                  (d[f"gt_y{suf}"] - d[f"{py}_y{suf}"]) ** 2)
    if len(err) == 0:
        return None
    return dict(n=len(err), mre=float(err.mean()), sd=float(err.std()),
                sdr={s: float((err < s).mean() * 100) for s in SDR_SOGLIE_MM})


def stampa_riga(modello, metodo, stage, nome_subset, stats):
    if stats is None:
        print(f"{modello:<4}{metodo:<9}{stage:<10}{nome_subset:<10}  nessun campione valido")
        return
    sdr_str = "  ".join(f"SDR{s:g}:{stats['sdr'][s]:>5.1f}%" for s in SDR_SOGLIE_MM)
    print(f"{modello:<4}{metodo:<9}{stage:<10}{nome_subset:<10}n={stats['n']:<5}"
          f"MRE={stats['mre']:>5.2f}mm  SD={stats['sd']:>5.2f}mm  {sdr_str}")


def report_tabella(df, export_csv=None):
    print(f"\n{'='*100}\nMRE/SD/SDR per modello x metodo x stage (26 / 19 classici / 10 CeLDA)\n{'='*100}")
    print(f"{'mod.':<4}{'metodo':<9}{'stage':<10}{'subset':<10}")
    righe = []
    for modello in sorted(df["modello"].unique()):
        dm = df[df["modello"] == modello]
        for metodo, suf in SUFFISSO.items():
            for stage, px, py in [("Stage1", "pred_stage1", "pred_stage1"), ("Stage1+2", "pred", "pred")]:
                for nome_subset, idxset in [("26lm", None), ("19lm", LANDMARK_19_CLASSICI), ("10 CeLDA", LANDMARK_10_CELDA)]:
                    d = dm if idxset is None else dm[dm["landmark_idx"].isin(idxset)]
                    stats = mre_sdr(d, suf, px, py)
                    stampa_riga(modello, metodo, stage, nome_subset, stats)
                    if stats is not None:
                        righe.append(dict(modello=modello, metodo=metodo, stage=stage, subset=nome_subset,
                                           n=stats["n"], mre=stats["mre"], sd=stats["sd"], **{
                                               f"sdr@{s}mm": stats["sdr"][s] for s in SDR_SOGLIE_MM}))
        print()
    if export_csv:
        pd.DataFrame(righe).to_csv(export_csv, index=False)
        print(f"Esportato {export_csv}")


def report_per_landmark(df, modello, metodo, export_csv=None):
    suf = SUFFISSO[metodo]
    dm = df[df["modello"] == modello].copy()
    dm["e1"] = np.sqrt((dm[f"gt_x{suf}"] - dm[f"pred_stage1_x{suf}"]) ** 2 +
                        (dm[f"gt_y{suf}"] - dm[f"pred_stage1_y{suf}"]) ** 2)
    dm["e2"] = np.sqrt((dm[f"gt_x{suf}"] - dm[f"pred_x{suf}"]) ** 2 +
                        (dm[f"gt_y{suf}"] - dm[f"pred_y{suf}"]) ** 2)
    print(f"\n{'='*100}\nPER LANDMARK — modello={modello}, metodo={metodo}\n{'='*100}")
    print(f"{'idx':>3} {'nome':<7}{'n':>6}"
          f"{'MRE S1':>9}{'SD S1':>8}{'SDR2 S1':>9}"
          f"{'MRE S1+2':>10}{'SD S1+2':>9}{'SDR2 S1+2':>11}{'d_MRE':>8}{'d_SDR2':>8}")
    g = dm.groupby(["landmark_idx", "landmark_nome"]).agg(
        n=("e1", "size"),
        mre1=("e1", "mean"), sd1=("e1", "std"),
        mre2=("e2", "mean"), sd2=("e2", "std"),
        sdr1=("e1", lambda x: float((x < 2.0).mean() * 100)),
        sdr2=("e2", lambda x: float((x < 2.0).mean() * 100)),
    ).reset_index()
    g["d_mre"] = g["mre2"] - g["mre1"]
    g["d_sdr"] = g["sdr2"] - g["sdr1"]
    g = g.sort_values("landmark_idx")
    for _, r in g.iterrows():
        print(f"{int(r['landmark_idx']):>3} {r['landmark_nome']:<7}{int(r['n']):>6}"
              f"{r['mre1']:>9.3f}{r['sd1']:>8.3f}{r['sdr1']:>8.1f}%"
              f"{r['mre2']:>10.3f}{r['sd2']:>9.3f}{r['sdr2']:>10.1f}%{r['d_mre']:>+8.3f}{r['d_sdr']:>+7.1f}%")
    if export_csv:
        g.rename(columns={"mre1": "mre_stage1", "sd1": "sd_stage1", "sdr1": "sdr2mm_stage1",
                           "mre2": "mre_stage1+2", "sd2": "sd_stage1+2", "sdr2": "sdr2mm_stage1+2"}).to_csv(
            export_csv, index=False)
        print(f"Esportato {export_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--per-landmark", nargs=2, metavar=("MODELLO", "METODO"),
                     help="stampa il dettaglio per-landmark invece della tabella riassuntiva, es. v0 nuovo")
    ap.add_argument("--export-csv", default=None,
                     help="salva anche la tabella stampata (riassuntiva o per-landmark) in questo CSV, pronta per essere importata nel paper")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df["valido"] == 1].copy()
    print(f"Caricato {args.csv}: modelli={sorted(df['modello'].unique())}, "
          f"campioni per modello={dict(df.groupby('modello')['campione'].nunique())}")

    if args.per_landmark:
        report_per_landmark(df, args.per_landmark[0], args.per_landmark[1], export_csv=args.export_csv)
    else:
        report_tabella(df, export_csv=args.export_csv)


if __name__ == "__main__":
    main()
