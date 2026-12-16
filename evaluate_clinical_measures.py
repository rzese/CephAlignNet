"""
Evaluates how Stage 1 (and Stage 1+Stage 2) landmark error propagates into
standard cephalometric angles/distances (SNA, SNB, ANB, mandibular plane,
overjet, ...), by computing each measure from both the ground-truth and the
predicted landmarks and comparing them, on the same Aariz+ISBI validation
split used by evaluate_refine.py.

Landmark coordinates are converted to physical, isotropic mm individually
per sample (using that sample's own original width/height and pixel size),
rather than the single global-width approximation used for the headline MRE
in evaluate_refine.py — angles are sensitive to any x/y scale mismatch, so
this step matters here even though it barely affects the average radial
landmark error.

Usage:
    python evaluate_clinical_measures.py \
        --stage1 modello_heatmap.pth --stage2 modello_refine.pth \
        [--aariz-path data/Aariz] [--isbi-path data/Cepha400] \
        [--no-tta] [--csv-dir out/]
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split
from functools import partial
import torch.nn.functional as F

from src.datasets import Datasets
from src.model_refine import RefinementNet
from src.cephalometric_measures import compute_measures, MEASURE_NAMES, MEASURE_UNITS

from evaluate_refine import (
    CONFIG as EVAL_CONFIG, carica_stage1, predici_con_tta, applica_stage2,
    decodifica, NOMI, CATEGORIE,
)

CONFIG = dict(EVAL_CONFIG)  # same dataset/TTA/model settings as evaluate_refine.py


def collate_fn_con_dims(batch, img_size=512):
    """Like evaluate_refine.collate_fn, but also returns each sample's
    original (width, height) in pixels, needed to undo the per-axis
    normalization isotropically when converting back to mm."""
    immagini, punti, masks, bboxes, pixel_sizes = zip(*batch)
    imgs_r = [F.interpolate(img.unsqueeze(0), size=(img_size, img_size),
                             mode='bilinear', align_corners=False).squeeze(0)
              for img in immagini]
    punti_pad, masks_pad, dims = [], [], []
    for img_orig, p, m in zip(immagini, punti, masks):
        w_orig, h_orig = float(img_orig.shape[2]), float(img_orig.shape[1])
        p_s = p.clone()
        p_s[:, 0] = p[:, 0] / w_orig
        p_s[:, 1] = p[:, 1] / h_orig
        n = p_s.shape[0]
        pp = torch.zeros(26, 2); pm = torch.zeros(26)
        pp[:n] = p_s[:n]; pm[:n] = m[:n]
        punti_pad.append(pp); masks_pad.append(pm)
        dims.append(torch.tensor([w_orig, h_orig], dtype=torch.float32))
    return (torch.stack(imgs_r), torch.stack(punti_pad), torch.stack(masks_pad),
            torch.stack(bboxes), torch.stack(pixel_sizes), torch.stack(dims))


def coords_norm_a_mm(coords_norm, dims, pixel_sizes):
    """Converts (B, N, 2) normalized [0,1] coordinates (x normalized by the
    sample's original width, y by its original height) to physical,
    isotropic mm, using that same sample's width/height/pixel_size — so the
    result is correct regardless of the original image's aspect ratio."""
    out = coords_norm.clone()
    out[:, :, 0] = coords_norm[:, :, 0] * dims[:, 0:1] * pixel_sizes.unsqueeze(1)
    out[:, :, 1] = coords_norm[:, :, 1] * dims[:, 1:2] * pixel_sizes.unsqueeze(1)
    return out


def valuta(stage1, stage2, loader, device, config):
    """
    Runs inference over the whole loader and returns:
      - risultati_misure: {measure_name: [(gt, pred), ...]} over every
        sample where that measure's required landmarks are all valid;
      - errori_landmark: list (per landmark index) of per-sample radial
        errors in mm, computed directly in physical mm (exact, no
        global-width approximation).
    Uses Stage 2 refinement too when `stage2` is not None.
    """
    stage1.eval()
    if stage2 is not None:
        stage2.eval()
    risultati_misure = {m: [] for m in MEASURE_NAMES}
    errori_landmark = [[] for _ in range(config["num_landmarks"])]

    with torch.no_grad():
        for immagini, punti, mask, _, pixel_sizes, dims in loader:
            immagini = immagini.to(device)
            punti = punti.to(device)
            mask = mask.to(device)
            pixel_sizes = pixel_sizes.to(device)
            dims = dims.to(device)

            if config.get("usa_tta", True):
                pred_coords, x_out = predici_con_tta(stage1, immagini, config)
                pred_coords = pred_coords.to(device)
            else:
                pred_raw, x_out = stage1(immagini)
                pred_coords = decodifica(pred_raw, config).to(device)

            B, N = mask.shape
            pred_coords = pred_coords[:, :N, :]
            if stage2 is not None and x_out is not None:
                pred_coords = applica_stage2(stage2, x_out, pred_coords, config, device)

            gt_mm   = coords_norm_a_mm(punti, dims, pixel_sizes).cpu().numpy()
            pred_mm = coords_norm_a_mm(pred_coords, dims, pixel_sizes).cpu().numpy()
            mask_np = mask.cpu().numpy()

            radiale = np.sqrt(((gt_mm - pred_mm) ** 2).sum(axis=2))  # (B, N) mm
            for b in range(B):
                for i in range(N):
                    if mask_np[b, i] == 1.0:
                        errori_landmark[i].append(float(radiale[b, i]))

                gt_misure   = compute_measures(gt_mm[b],   mask_np[b])
                pred_misure = compute_measures(pred_mm[b], mask_np[b])
                for name in MEASURE_NAMES:
                    gv, pv = gt_misure[name], pred_misure[name]
                    if gv is not None and pv is not None:
                        risultati_misure[name].append((gv, pv))

    return risultati_misure, errori_landmark


def aggrega_misure(risultati_misure):
    """For each measure: n campioni validi, ME (errore medio con segno,
    pred-gt), MAE, RMSE, SD dell'errore e correlazione di Pearson GT/pred."""
    stats = {}
    for name, coppie in risultati_misure.items():
        if not coppie:
            stats[name] = None
            continue
        gt   = np.array([g for g, p in coppie])
        pred = np.array([p for g, p in coppie])
        err  = pred - gt
        stats[name] = dict(
            n=len(err),
            me=float(np.mean(err)),
            mae=float(np.mean(np.abs(err))),
            rmse=float(np.sqrt(np.mean(err ** 2))),
            sd=float(np.std(err)),
            r=float(np.corrcoef(gt, pred)[0, 1]) if len(err) > 1 and np.std(gt) > 1e-9 else None,
        )
    return stats


def stampa_report_misure(titolo, stats):
    print(f"\n{'='*78}\n{titolo}\n{'='*78}")
    print(f"{'Misura':<32}{'n':>5}{'ME':>9}{'MAE':>9}{'RMSE':>9}{'SD':>9}{'r':>8}")
    print("-" * 78)
    for name in MEASURE_NAMES:
        s = stats.get(name)
        u = "°" if MEASURE_UNITS[name] == "deg" else "mm"
        if s is None:
            print(f"{name:<32}{'—':>5}  nessun campione valido")
            continue
        r_str = f"{s['r']:.3f}" if s['r'] is not None else "n/a"
        print(f"{name:<32}{s['n']:>5}{s['me']:>7.2f}{u:<2}{s['mae']:>7.2f}{u:<2}"
              f"{s['rmse']:>7.2f}{u:<2}{s['sd']:>7.2f}{u:<2}{r_str:>8}")


def stampa_report_landmark(titolo, errori_landmark):
    """Breve tabella MRE per landmark, in mm fisici esatti (nessuna
    approssimazione di larghezza globale), per confronto diretto con
    l'errore sulle misure cliniche."""
    print(f"\n{'='*55}\n{titolo}\n{'='*55}")
    mre_lm = [np.mean(e) if e else None for e in errori_landmark]
    validi = [v for v in mre_lm if v is not None]
    print(f"MRE landmark globale: {np.mean(validi):.2f} mm" if validi else "nessun campione")
    for i, err in enumerate(mre_lm):
        if err is None:
            continue
        cat  = next((v for k, v in CATEGORIE.items() if (i + 1) in k), "")
        nome = NOMI[i] if i < len(NOMI) else str(i)
        print(f"  {nome:<6} [{cat:12s}] {err:>5.2f} mm")


# I 19 landmark classici (indici 0-18) sono gli stessi annotati dal
# pubblico dataset ISBI/Cepha400 e usati da AFPF/Khalid/BCNN e altri lavori
# in letteratura: restringere il calcolo a questo sottoinsieme permette un
# confronto a parita' di landmark, invece che sui 26 punti di questo progetto.
LANDMARK_19_CLASSICI = list(range(19))

# I 10 landmark usati da CeLDA (Wu et al., MICCAI 2024) non sono mai
# nominati nel loro paper/repo (restano "landmark 1..10" generici): questo
# sottoinsieme e' stato ricostruito a mano confrontando le immagini di
# esempio del paper con le nostre annotazioni — A, ANS, N, S, Sn, Pog`,
# UIT, UIA, LIT, LIA (LIA identificato con minore certezza).
LANDMARK_10_CELDA = [0, 1, 4, 10, 25, 24, 19, 20, 17, 21]  # A,ANS,N,S,Sn,Pog`,UIT,UIA,LIT,LIA

SDR_SOGLIE_MM = [2.0, 2.5, 3.0, 4.0]


def stampa_report_sottoinsieme(titolo, errori_landmark, indici):
    """MRE/SDR globali ricalcolati raggruppando solo gli errori dei
    landmark in `indici` (pooling diretto sui campioni raw, non media delle
    medie per landmark), nello stesso formato SDR della tabella di
    confronto con la letteratura nel paper."""
    print(f"\n{'='*55}\n{titolo}\n{'='*55}")
    pool = [e for i in indici for e in errori_landmark[i]]
    if not pool:
        print("nessun campione")
        return
    print(f"MRE: {np.mean(pool):.2f} mm  (n={len(pool)} landmark)")
    for s in SDR_SOGLIE_MM:
        print(f"  SDR@{s}mm: {np.mean([e < s for e in pool]) * 100:.1f}%")


def esporta_csv(csv_dir, tag, risultati_misure):
    """Scrive un CSV long-format (measure, gt, pred, err) per analisi
    successive (istogrammi, scatter plot, ecc.)."""
    os.makedirs(csv_dir, exist_ok=True)
    righe = []
    for name, coppie in risultati_misure.items():
        for gt, pred in coppie:
            righe.append(dict(measure=name, unit=MEASURE_UNITS[name],
                               gt=gt, pred=pred, err=pred - gt))
    path = os.path.join(csv_dir, f"misure_{tag}.csv")
    pd.DataFrame(righe).to_csv(path, index=False)
    print(f"Scritto {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1", default=CONFIG["stage1_path"])
    ap.add_argument("--stage2", default=CONFIG["stage2_path"])
    ap.add_argument("--modello", default=None,
                     help="checkpoint combinato modello_inferenza*.pth (alternativa a --stage1/--stage2)")
    ap.add_argument("--aariz-path", default=CONFIG["aariz_path"])
    ap.add_argument("--isbi-path", default=CONFIG["isbi_path"])
    ap.add_argument("--no-tta", action="store_true", help="disabilita la TTA (più rapido)")
    ap.add_argument("--csv-dir", default=None, help="se indicato, esporta i risultati per-campione in CSV in questa cartella")
    args = ap.parse_args()

    config = dict(CONFIG)
    config["stage1_path"] = args.stage1
    config["stage2_path"] = args.stage2
    config["aariz_path"]  = args.aariz_path
    config["isbi_path"]   = args.isbi_path
    if args.no_tta:
        config["usa_tta"] = False

    from src.modello_inferenza import scegli_device
    device = scegli_device()
    print(f"Device: {device}")

    if args.modello:
        print(f"Modello combinato: {args.modello}")
        from src.modello_inferenza import carica_modello_inferenza
        stage1, stage2 = carica_modello_inferenza(args.modello, device)
    else:
        print(f"Stage1: {config['stage1_path']} | Stage2: {config['stage2_path']}")
        stage1 = carica_stage1(config, device)
        stage2 = None
        if os.path.exists(config["stage2_path"]):
            ckpt2 = torch.load(config["stage2_path"], map_location=device, weights_only=False)
            in_channels = ckpt2.get("in_channels", 240)
            stage2 = RefinementNet(num_landmarks=config["num_landmarks"], in_channels=in_channels).to(device)
            stage2.load_state_dict(ckpt2["model_state_dict"])
            stage2.eval()
            print(f"Stage 2 caricato ({ckpt2.get('arch', 'CNN')}, in_ch={in_channels})")
        else:
            print("Stage 2 non trovato — valuto solo Stage 1")

    dataset = Datasets(aariz_path=config["aariz_path"], isbi_path=config["isbi_path"])
    n_val = int(len(dataset) * config["val_split"])
    _, val_ds = random_split(dataset, [len(dataset) - n_val, n_val],
                              generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False,
                             num_workers=0, collate_fn=partial(collate_fn_con_dims, img_size=config["img_size"]))

    print(f"Campioni di validazione: {len(val_ds)}")

    risultati1, errori_lm1 = valuta(stage1, None, val_loader, device, config)
    stats1 = aggrega_misure(risultati1)
    stampa_report_landmark("STAGE 1 — errore landmark (mm)", errori_lm1)
    stampa_report_sottoinsieme("STAGE 1 — solo 19 landmark classici (confronto letteratura ISBI)",
                                errori_lm1, LANDMARK_19_CLASSICI)
    stampa_report_sottoinsieme("STAGE 1 — solo 10 landmark CeLDA (confronto letteratura CeLDA)",
                                errori_lm1, LANDMARK_10_CELDA)
    stampa_report_misure("STAGE 1 — errore sulle misure cliniche", stats1)
    if args.csv_dir:
        esporta_csv(args.csv_dir, "stage1", risultati1)

    if stage2 is not None:
        risultati2, errori_lm2 = valuta(stage1, stage2, val_loader, device, config)
        stats2 = aggrega_misure(risultati2)
        stampa_report_landmark("STAGE 1 + STAGE 2 — errore landmark (mm)", errori_lm2)
        stampa_report_sottoinsieme("STAGE 1 + STAGE 2 — solo 19 landmark classici (confronto letteratura ISBI)",
                                    errori_lm2, LANDMARK_19_CLASSICI)
        stampa_report_sottoinsieme("STAGE 1 + STAGE 2 — solo 10 landmark CeLDA (confronto letteratura CeLDA)",
                                    errori_lm2, LANDMARK_10_CELDA)
        stampa_report_misure("STAGE 1 + STAGE 2 — errore sulle misure cliniche", stats2)
        if args.csv_dir:
            esporta_csv(args.csv_dir, "stage1+2", risultati2)

        print(f"\n{'='*78}\nMIGLIORAMENTO (MAE) DA STAGE 2\n{'='*78}")
        for name in MEASURE_NAMES:
            s1, s2 = stats1.get(name), stats2.get(name)
            if s1 is None or s2 is None:
                continue
            u = "°" if MEASURE_UNITS[name] == "deg" else "mm"
            d = s1["mae"] - s2["mae"]
            print(f"{name:<32} {s1['mae']:>6.2f}{u} -> {s2['mae']:>6.2f}{u}  ({d:+.2f}{u})")


if __name__ == "__main__":
    main()
