"""
tabelle_articolo.py — all the result tables of the uncertainty paper, from the
per-point CSVs written by analisi_stage2.py (no models, no GPU).

    python tabelle_articolo.py --dir esperimenti_crop/probabilistic
    python tabelle_articolo.py --dir <dir> --salva risultati_articolo    # also one CSV per table

Expects in --dir: analisi_stage2.csv (validation) and, when present,
analisi_stage2_test_aariz.csv, analisi_stage2_test_isbi1.csv,
analisi_stage2_test_isbi2.csv, analisi_stage2_unife.csv.

Errors are those of the final pipeline (Stage 1 + Stage 2 fused with
src/parametri_stage2.py); Stage 1 alone is shown for comparison.

Uncertainty sources compared (all in mm):
  tta     sigma_tta, spread of the 8 TTA predictions (Stage 1)
  heatmap spread of the Stage 1 heatmap distribution
  totale  sqrt(heatmap^2 + tta^2): what predict_heatmap.py shows by default
  fusa    sigma_tta * s2 / sqrt(sigma_tta^2 + s2^2), s2 = c * Stage 2 spread:
          uncertainty of the inverse-variance fusion
Each source is turned into a radius r = q_k * sigma with a per-landmark
conformal factor q_k estimated on the validation set (target 90%); on the
validation set itself coverage is measured with q_k from the even images on
the odd ones. Every threshold used on the test sets is fixed on validation.

Sections:
  A  accuracy per set: MRE ± SD over points, SDR as mean ± SD over images
  B  per landmark, per set: Stage 1 and final MRE ± SD, final SDR
  C  uncertainty quality per set and source: Spearman (95% CI, bootstrap over
     images), AUROC for errors > 2 / 3 mm, coverage and mean radius
  D  per landmark: coverage, Spearman (main source)
  E  human-in-the-loop, point level: the points with the largest radius are
     sent to review. (1) review quota fixed per set; (2) radius threshold
     fixed in mm. For the accepted points: MRE ± SD, SDR; share of the large
     errors caught; compared with a random review of the same size
  F  human-in-the-loop, image level: images ranked by their mean normalized
     radius; share of the images with an error > 3 / 5 mm caught, AUROC
  G  systematic error per landmark (mean error vector) — external set
  H  accuracy and coverage vs field of view width (if the CSV has larg_mm)
"""
import argparse
import csv
import os

import numpy as np

from src.parametri_stage2 import FUSIONE_STAGE2
from strategie_stage2 import carica, errori, peso_fusione, sigma2

SDR_MM = [2.0, 2.5, 3.0, 4.0]
COPERTURA = 0.9
FONTI = ("tta", "heatmap", "totale", "fusa")
FONTE_PRINCIPALE = "fusa"
QUOTE = [0.0, 0.05, 0.10, 0.20, 0.30]
SOGLIE_RAGGIO = [2.0, 2.5, 3.0, 4.0]
INSIEMI = [("validation", "analisi_stage2.csv"), ("aariz", "analisi_stage2_test_aariz.csv"),
           ("isbi1", "analisi_stage2_test_isbi1.csv"), ("isbi2", "analisi_stage2_test_isbi2.csv"),
           ("unife", "analisi_stage2_unife.csv")]
ORDINE = ["A", "ANS", "B", "Me", "N", "Or", "Pog", "PNS", "Pn", "R", "S", "Ar", "Co", "Gn", "Go",
          "Po", "LPM", "LIT", "LMT", "UIT", "UIA", "LIA", "Ls", "Li", "Pog`", "Sn"]
RNG = np.random.default_rng(0)
TABELLE = {}


# ─── loading ──────────────────────────────────────────────────────────────────
def carica_insieme(path):
    d = carica(path)
    p = FUSIONE_STAGE2
    w = peso_fusione(d, "d", p["c"], p["p"], p["floor_mm"])
    d["err1"] = np.linalg.norm(d["e1"], axis=1)
    d["vett"] = d["e1"] + w[:, None] * d["d"]           # final error vector, mm
    d["err"] = errori(d, w, "d")
    s1, s2 = d["sigma_tta"], p["c"] * sigma2(d, "d")
    d["sig_tta"], d["sig_heatmap"] = s1, d["sigma_heatmap"]
    d["sig_totale"] = np.sqrt(d["sigma_heatmap"] ** 2 + s1 ** 2)
    d["sig_fusa"] = s1 * s2 / np.sqrt(s1 ** 2 + s2 ** 2)
    with open(path) as f:
        r0 = next(csv.DictReader(f))
    if "larg_mm" in r0:
        with open(path) as f:
            d["larg_mm"] = np.array([float(r["larg_mm"]) for r in csv.DictReader(f)])
    return d


# ─── statistics ───────────────────────────────────────────────────────────────
def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def auroc(score, positivo):
    """Probability that a random large error has a higher score than a random small one."""
    pos, neg = score[positivo], score[~positivo]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bootstrap_ic(d, funzione, n=1000):
    """95% interval of funzione(subset) resampling the images."""
    imm = np.unique(d["img"])
    indici = {i: np.flatnonzero(d["img"] == i) for i in imm}
    valori = []
    for _ in range(n):
        sel = np.concatenate([indici[i] for i in RNG.choice(imm, len(imm))])
        valori.append(funzione(sel))
    return np.nanpercentile(valori, [2.5, 97.5])


def quantile_conforme(punteggi, copertura):
    n = len(punteggi)
    if n < 4:
        return None
    k = min(n, int(np.ceil((n + 1) * copertura)))
    return float(np.sort(punteggi)[k - 1])


def fattori_q(d, fonte, sel=None):
    """Per-landmark conformal factor of a source, estimated on the points sel."""
    sel = np.ones(len(d["err"]), bool) if sel is None else sel
    s = d[f"sig_{fonte}"]
    return {lm: quantile_conforme(d["err"][sel & (d["landmark"] == lm)] /
                                  np.maximum(s[sel & (d["landmark"] == lm)], 1e-9), COPERTURA)
            for lm in np.unique(d["landmark"])}


def raggi(d, fonte, q):
    return np.array([q.get(lm) or np.nan for lm in d["landmark"]]) * d[f"sig_{fonte}"]


def sdr_immagini(e, img):
    """Per threshold: mean and SD over the images of the share of points within it."""
    imm = np.unique(img)
    m = np.array([[(e[img == i] < t).mean() * 100 for t in SDR_MM] for i in imm])
    return m.mean(0), m.std(0, ddof=1) if len(imm) > 1 else np.zeros(len(SDR_MM))


def fmt_ms(m, s, dec=2):
    return f"{m:.{dec}f} ± {s:.{dec}f}"


def registra(nome, intest, righe, salva):
    TABELLE[nome] = (intest, righe)
    larghezze = [max(len(str(x)) for x in col) for col in zip(intest, *righe)]
    print("  " + "  ".join(str(x).rjust(l) for x, l in zip(intest, larghezze)))
    for r in righe:
        print("  " + "  ".join(str(x).rjust(l) for x, l in zip(r, larghezze)))
    if salva:
        os.makedirs(salva, exist_ok=True)
        with open(os.path.join(salva, f"{nome}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(intest)
            w.writerows(righe)


def titolo(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


# ─── sections ─────────────────────────────────────────────────────────────────
def sezione_a(dati, salva):
    titolo("A. Accuracy per set — MRE ± SD over points; SDR (%) mean ± SD over images")
    righe = []
    for nome, d in dati.items():
        for conf, e in (("Stage 1", d["err1"]), ("final", d["err"])):
            m, s = sdr_immagini(e, d["img"])
            righe.append([nome, conf, len(np.unique(d["img"])), len(e), fmt_ms(e.mean(), e.std(ddof=1)),
                          f"{np.median(e):.2f}"] + [fmt_ms(a, b, 1) for a, b in zip(m, s)])
    registra("A_accuratezza", ["set", "config", "img", "points", "MRE", "median"] +
             [f"SDR{t:g}" for t in SDR_MM], righe, salva)


def sezione_b(dati, salva):
    titolo("B. Per landmark — MRE ± SD (mm) Stage 1 and final; final SDR (%)")
    for nome, d in dati.items():
        print(f"\n  [{nome}]")
        righe = []
        for lm in ORDINE:
            sel = d["landmark"] == lm
            if not sel.any():
                continue
            e1, e = d["err1"][sel], d["err"][sel]
            righe.append([lm, sel.sum(), fmt_ms(e1.mean(), e1.std(ddof=1)), fmt_ms(e.mean(), e.std(ddof=1))] +
                         [f"{(e < t).mean() * 100:.1f}" for t in SDR_MM])
        registra(f"B_landmark_{nome}", ["lm", "n", "MRE S1", "MRE final"] + [f"SDR{t:g}" for t in SDR_MM],
                 righe, salva)


def sezione_c(dati, q_val, q_pari, salva):
    titolo("C. Uncertainty quality — Spearman [95% CI], AUROC, coverage of the 90% radius")
    righe = []
    for nome, d in dati.items():
        for fonte in FONTI:
            s = d[f"sig_{fonte}"]
            rho = spearman(s, d["err"])
            ic = bootstrap_ic(d, lambda sel: spearman(s[sel], d["err"][sel]), n=300)
            if nome == "validation":
                dispari = d["img"] % 2 == 1
                r = raggi(d, fonte, q_pari[fonte])
                cop, rm = (d["err"] <= r)[dispari].mean() * 100, np.nanmean(r[dispari])
            else:
                r = raggi(d, fonte, q_val[fonte])
                cop, rm = (d["err"] <= r).mean() * 100, np.nanmean(r)
            righe.append([nome, fonte, f"{rho:+.2f} [{ic[0]:+.2f}, {ic[1]:+.2f}]",
                          f"{auroc(r, d['err'] > 2):.2f}", f"{auroc(r, d['err'] > 3):.2f}",
                          f"{cop:.1f}", f"{rm:.2f}"])
    registra("C_incertezza", ["set", "source", "Spearman", "AUROC>2mm", "AUROC>3mm", "coverage%",
                              "radius mm"], righe, salva)


def sezione_d(dati, q_val, salva):
    titolo(f"D. Per landmark — coverage (%) and Spearman, source '{FONTE_PRINCIPALE}'")
    intest, righe = ["lm"], []
    for nome in dati:
        intest += [f"cov {nome}", f"rho {nome}"]
    for lm in ORDINE:
        r = [lm]
        for nome, d in dati.items():
            sel = d["landmark"] == lm
            if sel.sum() < 5:
                r += ["", ""]
                continue
            rg = raggi(d, FONTE_PRINCIPALE, q_val[FONTE_PRINCIPALE])[sel]
            r += [f"{(d['err'][sel] <= rg).mean() * 100:.0f}",
                  f"{spearman(d[f'sig_{FONTE_PRINCIPALE}'][sel], d['err'][sel]):+.2f}"]
        righe.append(r)
    registra("D_landmark_incertezza", intest, righe, salva)


def metriche_accettati(d, accettati):
    e = d["err"][accettati]
    grandi = [(d["err"] > t) for t in (2, 3, 4)]
    presi = [(g & ~accettati).sum() / max(g.sum(), 1) * 100 for g in grandi]
    return e, presi


def sezione_e(dati, q_val, salva):
    titolo(f"E. Human-in-the-loop, point level (source '{FONTE_PRINCIPALE}', radius = q_k * sigma)")
    print("  'caught' = share of the errors > 2 / 3 / 4 mm that are among the reviewed points"
          " (a random review of the same size catches reviewed %)")
    righe = []
    for nome, d in dati.items():
        r = raggi(d, FONTE_PRINCIPALE, q_val[FONTE_PRINCIPALE])
        ordine = np.argsort(-np.nan_to_num(r, nan=np.inf))
        for quota in QUOTE:
            acc = np.ones(len(r), bool)
            acc[ordine[:int(round(quota * len(r)))]] = False
            e, presi = metriche_accettati(d, acc)
            righe.append([nome, f"quota {quota:.0%}", f"{(~acc).mean() * 100:.1f}",
                          fmt_ms(e.mean(), e.std(ddof=1)), f"{(e < 2).mean() * 100:.1f}",
                          f"{(e < 4).mean() * 100:.1f}", f"{(e > 4).sum()}"] + [f"{x:.0f}" for x in presi])
        for soglia in SOGLIE_RAGGIO:
            acc = ~(r > soglia)
            e, presi = metriche_accettati(d, acc)
            righe.append([nome, f"radius>{soglia:g}mm", f"{(~acc).mean() * 100:.1f}",
                          fmt_ms(e.mean(), e.std(ddof=1)), f"{(e < 2).mean() * 100:.1f}",
                          f"{(e < 4).mean() * 100:.1f}", f"{(e > 4).sum()}"] + [f"{x:.0f}" for x in presi])
    registra("E_revisione_punti", ["set", "rule", "reviewed%", "MRE accepted", "SDR2 acc", "SDR4 acc",
                                   "n>4mm acc", "caught>2", "caught>3", "caught>4"], righe, salva)


def sezione_f(dati, q_val, salva):
    titolo("F. Human-in-the-loop, image level — images ranked by their mean radius / median radius "
           "of the landmark on validation")
    dv = dati["validation"]
    rv = raggi(dv, FONTE_PRINCIPALE, q_val[FONTE_PRINCIPALE])
    mediana = {lm: np.nanmedian(rv[dv["landmark"] == lm]) for lm in np.unique(dv["landmark"])}
    righe = []
    for nome, d in dati.items():
        r = raggi(d, FONTE_PRINCIPALE, q_val[FONTE_PRINCIPALE])
        rel = r / np.array([mediana.get(lm, np.nan) for lm in d["landmark"]])
        imm = np.unique(d["img"])
        punteggio = np.array([np.nanmean(rel[d["img"] == i]) for i in imm])
        cattive = {t: np.array([(d["err"][d["img"] == i] > t).any() for i in imm]) for t in (3, 5)}
        ordine = np.argsort(-punteggio)
        for quota in (0.10, 0.20, 0.30):
            rev = np.zeros(len(imm), bool)
            rev[ordine[:int(round(quota * len(imm)))]] = True
            righe.append([nome, f"{quota:.0%}"] +
                          [f"{cattive[t].sum()}  {(cattive[t] & rev).sum() / max(cattive[t].sum(), 1) * 100:.0f}%"
                           for t in (3, 5)] + [f"{auroc(punteggio, cattive[t]):.2f}" for t in (3, 5)])
    registra("F_revisione_immagini", ["set", "images reviewed", "img err>3: n  caught",
                                      "img err>5: n  caught", "AUROC>3", "AUROC>5"], righe, salva)


def sezione_g(dati, salva):
    titolo("G. Systematic error per landmark — mean final error vector (x right, y down, mm)")
    for nome in [n for n in dati if n != "validation"]:
        d = dati[nome]
        print(f"\n  [{nome}]")
        righe = []
        for lm in ORDINE:
            sel = d["landmark"] == lm
            if not sel.any():
                continue
            b = d["vett"][sel].mean(0)
            mre = d["err"][sel].mean()
            righe.append([lm, f"{b[0]:+.2f}", f"{b[1]:+.2f}", f"{np.linalg.norm(b):.2f}", f"{mre:.2f}",
                          f"{np.linalg.norm(b) ** 2 / (d['err'][sel] ** 2).mean() * 100:.0f}"])
        registra(f"G_sistematico_{nome}", ["lm", "bias x", "bias y", "|bias|", "MRE",
                                           "% of mean sq. error"], righe, salva)


def sezione_h(dati, q_val, salva):
    titolo("H. Field of view width — accuracy and coverage per width tertile")
    righe = []
    for nome, d in dati.items():
        if "larg_mm" not in d:
            continue
        r = raggi(d, FONTE_PRINCIPALE, q_val[FONTE_PRINCIPALE])
        bordi = np.quantile(d["larg_mm"], [0, 1 / 3, 2 / 3, 1])
        for k in range(3):
            sel = (d["larg_mm"] >= bordi[k]) & (d["larg_mm"] <= bordi[k + 1] if k == 2 else d["larg_mm"] < bordi[k + 1])
            e = d["err"][sel]
            righe.append([nome, f"{bordi[k]:.0f}-{bordi[k + 1]:.0f}", len(np.unique(d["img"][sel])),
                          fmt_ms(e.mean(), e.std(ddof=1)), f"{(e < 2).mean() * 100:.1f}",
                          f"{(d['err'][sel] <= r[sel]).mean() * 100:.1f}", f"{np.nanmean(r[sel]):.2f}"])
    if righe:
        registra("H_campo_visivo", ["set", "width mm", "img", "MRE", "SDR2", "coverage%", "radius"],
                 righe, salva)
    else:
        print("  no larg_mm column: re-run analisi_stage2.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--salva", help="folder for one CSV per table")
    a = ap.parse_args()
    dati = {}
    for nome, f in INSIEMI:
        path = os.path.join(a.dir, f)
        if os.path.exists(path):
            dati[nome] = carica_insieme(path)
        else:
            print(f"[skip] {path} not found")
    if "validation" not in dati:
        raise SystemExit("analisi_stage2.csv (validation) is needed for the calibration")
    dv = dati["validation"]
    q_val = {f: fattori_q(dv, f) for f in FONTI}
    q_pari = {f: fattori_q(dv, f, dv["img"] % 2 == 0) for f in FONTI}
    print(f"Fusion {FUSIONE_STAGE2} | coverage target {COPERTURA:.0%} | sets: {', '.join(dati)}")
    sezione_a(dati, a.salva)
    sezione_b(dati, a.salva)
    sezione_c(dati, q_val, q_pari, a.salva)
    sezione_d(dati, q_val, a.salva)
    sezione_e(dati, q_val, a.salva)
    sezione_f(dati, q_val, a.salva)
    sezione_g(dati, a.salva)
    sezione_h(dati, q_val, a.salva)


if __name__ == "__main__":
    main()
