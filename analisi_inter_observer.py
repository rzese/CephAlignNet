"""
Inter-observer variability su Aariz: per ogni caso con ENTRAMBE le
annotazioni (Senior e Junior orthodontist), calcola la discrepanza fra i
due annotatori umani, con lo stesso formato (MRE/SDR per landmark, errore
sulle misure cliniche) usato per valutare il modello — cosi' il confronto
"errore del modello vs errore umano" (R1) e' diretto.

Non serve alcun modello: usa solo le due annotazioni gia' presenti nel
dataset Aariz (mai utilizzate separatamente altrove nel progetto, che le
media subito in un'unica groundtruth).

Uso:
    python analisi_inter_observer.py [--aariz-path data/Aariz] [--csv-dir out/]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.dataset import SYMBOL_ORDER
from src.cephalometric_measures import compute_measures, MEASURE_NAMES, MEASURE_UNITS

NOMI = SYMBOL_ORDER
NUM_LANDMARKS = len(SYMBOL_ORDER)
CATEGORIE = {range(1, 16): "skeletal", range(16, 22): "dental", range(22, 27): "soft tissue"}
SDR_THRESHOLDS_MM = [2.0, 2.5, 3.0, 4.0]


def _parse_json(path):
    with open(path, "r") as f:
        data = json.load(f)
    lm_dict = {item["symbol"]: [item["value"]["x"], item["value"]["y"]] for item in data["landmarks"]}
    return np.array([lm_dict.get(sym, [0.0, 0.0]) for sym in SYMBOL_ORDER], dtype=np.float32)


def trova_casi_doppi(aariz_path):
    """Ritorna [(fname, senior_json, junior_json, split), ...] per ogni
    caso con entrambe le annotazioni, su tutti gli split (train+valid+test)."""
    casi = []
    for split in ["train", "valid", "test"]:
        img_dir = os.path.join(aariz_path, split, "Cephalograms")
        senior_dir = os.path.join(aariz_path, split, "Annotations", "Cephalometric Landmarks", "Senior Orthodontists")
        junior_dir = os.path.join(aariz_path, split, "Annotations", "Cephalometric Landmarks", "Junior Orthodontists")
        if not os.path.isdir(img_dir) or not os.path.isdir(junior_dir):
            continue
        for f in os.listdir(img_dir):
            fname = os.path.splitext(f)[0]
            sp = os.path.join(senior_dir, fname + ".json")
            jp = os.path.join(junior_dir, fname + ".json")
            if os.path.exists(sp) and os.path.exists(jp):
                casi.append((fname, sp, jp, split))
    return casi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aariz-path", default="data/Aariz")
    ap.add_argument("--csv-dir", default=None)
    args = ap.parse_args()

    csv_path = os.path.join(args.aariz_path, "cephalogram_machine_mappings.csv")
    pixel_size_map = {}
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        pixel_size_map = dict(zip(df["cephalogram_id"], df["pixel_size"]))
    default_pixel_size = 0.1

    casi = trova_casi_doppi(args.aariz_path)
    print(f"Casi con doppia annotazione (Senior + Junior): {len(casi)}")

    errori_landmark = [[] for _ in range(NUM_LANDMARKS)]
    risultati_misure = {m: [] for m in MEASURE_NAMES}

    for fname, sp, jp, split in casi:
        senior = _parse_json(sp)
        junior = _parse_json(jp)
        mask = ~((senior[:, 0] == 0) & (senior[:, 1] == 0)) & ~((junior[:, 0] == 0) & (junior[:, 1] == 0))
        if mask.sum() == 0:
            continue

        pixel_size = pixel_size_map.get(fname, default_pixel_size)
        senior_mm = senior * pixel_size
        junior_mm = junior * pixel_size

        radiale = np.sqrt(((senior_mm - junior_mm) ** 2).sum(axis=1))
        for i in range(NUM_LANDMARKS):
            if mask[i]:
                errori_landmark[i].append(float(radiale[i]))

        misure_senior = compute_measures(senior_mm, mask)
        misure_junior = compute_measures(junior_mm, mask)
        for name in MEASURE_NAMES:
            gv, pv = misure_senior.get(name), misure_junior.get(name)
            if gv is not None and pv is not None:
                risultati_misure[name].append((gv, pv))

    # ── Report landmark ──────────────────────────────────────────────
    tutti = [e for lista in errori_landmark for e in lista]
    print(f"\n{'='*55}\nINTER-OBSERVER (Senior vs Junior) — errore landmark\n{'='*55}")
    print(f"MRE globale: {np.mean(tutti):.2f} mm  (n={len(tutti)} landmark)")
    for s in SDR_THRESHOLDS_MM:
        print(f"  entro {s}mm: {np.mean([e < s for e in tutti]) * 100:.1f}%")
    print(f"\n{'Landmark':<6} {'Cat':12} {'MRE':>6}")
    for i, lista in enumerate(errori_landmark):
        if not lista:
            continue
        cat = next((v for k, v in CATEGORIE.items() if (i + 1) in k), "")
        print(f"  {NOMI[i]:<5} [{cat:12s}] {np.mean(lista):>5.2f}mm  (n={len(lista)})")

    # ── Report misure cliniche ───────────────────────────────────────
    print(f"\n{'='*78}\nINTER-OBSERVER — discrepanza sulle misure cliniche\n{'='*78}")
    print(f"{'Misura':<32}{'n':>5}{'ME':>9}{'MAE':>9}{'RMSE':>9}{'SD':>9}{'r':>8}")
    print("-" * 78)
    stats = {}
    for name in MEASURE_NAMES:
        coppie = risultati_misure[name]
        u = "°" if MEASURE_UNITS[name] == "deg" else "mm"
        if not coppie:
            print(f"{name:<32}{'—':>5}  nessun campione valido")
            continue
        gt = np.array([g for g, p in coppie]); pred = np.array([p for g, p in coppie])
        err = pred - gt
        r = np.corrcoef(gt, pred)[0, 1] if len(err) > 1 and np.std(gt) > 1e-9 else float("nan")
        stats[name] = dict(n=len(err), me=np.mean(err), mae=np.mean(np.abs(err)),
                            rmse=np.sqrt(np.mean(err ** 2)), sd=np.std(err), r=r)
        s = stats[name]
        print(f"{name:<32}{s['n']:>5}{s['me']:>7.2f}{u:<2}{s['mae']:>7.2f}{u:<2}"
              f"{s['rmse']:>7.2f}{u:<2}{s['sd']:>7.2f}{u:<2}{s['r']:>8.3f}")

    if args.csv_dir:
        os.makedirs(args.csv_dir, exist_ok=True)
        righe = [dict(measure=name, unit=MEASURE_UNITS[name], senior=g, junior=p, err=p - g)
                 for name, coppie in risultati_misure.items() for g, p in coppie]
        path = os.path.join(args.csv_dir, "inter_observer_misure.csv")
        pd.DataFrame(righe).to_csv(path, index=False)
        print(f"\nScritto {path}")


if __name__ == "__main__":
    main()
