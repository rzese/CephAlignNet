"""
Valuta Stage1 (no TTA, no Stage2) sul validation set ESATTO indicato da
split_val.csv (280 campioni, con nome file e split originale), bypassando
completamente random_split/seed — non serve piu' indovinare l'ordine di
os.listdir(), si carica direttamente il file giusto per nome.

Uso:
    python valuta_split_esatto.py --modello <path.pth> --tag v0 \
        --split-csv ../split_val.csv --out risultati/_<tag>_split_esatto.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from functools import partial

from src.datasets import Datasets
from src.modello_inferenza import carica_modello_inferenza, scegli_device
from evaluate_refine import NOMI, decodifica, carica_stage1, predici_con_tta, applica_stage2, CONFIG as EVAL_CONFIG
from evaluate_clinical_measures import collate_fn_con_dims

LARGHEZZA_ORIG_PX = EVAL_CONFIG["larghezza_orig_px"]


def coords_norm_a_mm_vecchio(coords_norm, pixel_sizes):
    mm = (LARGHEZZA_ORIG_PX * pixel_sizes).unsqueeze(1)
    out = coords_norm.clone()
    out[:, :, 0] = coords_norm[:, :, 0] * mm
    out[:, :, 1] = coords_norm[:, :, 1] * mm
    return out


def coords_norm_a_mm_nuovo(coords_norm, dims, pixel_sizes):
    out = coords_norm.clone()
    out[:, :, 0] = coords_norm[:, :, 0] * dims[:, 0:1] * pixel_sizes.unsqueeze(1)
    out[:, :, 1] = coords_norm[:, :, 1] * dims[:, 1:2] * pixel_sizes.unsqueeze(1)
    return out


def costruisci_indici_esatti(dataset, split_df):
    """Mappa ogni riga di split_val.csv all'indice globale corrispondente
    dentro `dataset` (Datasets aggregato: Aariz poi ISBI poi Tracciati)."""
    # Aariz: self.samples è lista di (fname_senza_ext, split, ext)
    aariz_lookup = {}
    for idx, (fname, sp, ext) in enumerate(dataset.aariz.samples):
        aariz_lookup[(fname, sp)] = idx

    # ISBI: self.samples è lista di (n, img_path)
    isbi_lookup = {}
    for idx, (n, _path) in enumerate(dataset.isbi.samples):
        isbi_lookup[n] = idx

    indici = []
    mancanti = []
    for _, row in split_df.iterrows():
        if row["dataset"] == "Aariz":
            fname = os.path.splitext(row["file"])[0]
            sp = row["split_originale"]
            key = (fname, sp)
            if key in aariz_lookup:
                indici.append(aariz_lookup[key])
            else:
                mancanti.append(("Aariz", row["file"], sp))
        else:  # ISBI
            n = int(os.path.splitext(row["file"])[0])
            if n in isbi_lookup:
                indici.append(dataset.len_aariz + isbi_lookup[n])
            else:
                mancanti.append(("ISBI", row["file"], None))

    if mancanti:
        print(f"ATTENZIONE: {len(mancanti)} campioni di split_val.csv non trovati sul disco:")
        for m in mancanti[:20]:
            print("  ", m)

    return indici


def identifica_sorgente(dataset, idx):
    from src.dataset_isbi import IMG_SUBFOLDERS
    if idx < dataset.len_aariz:
        return "aariz"
    isbi_idx = idx - dataset.len_aariz
    if isbi_idx >= dataset.len_isbi:
        return "tracciati"
    n, _ = dataset.isbi.samples[isbi_idx]
    sub = next((nome for nome, rng in IMG_SUBFOLDERS if n in rng), "?")
    return {"TrainingData": "isbi_training", "Test1Data": "isbi_test1",
            "Test2Data": "isbi_test2"}.get(sub, "isbi_?")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", default=None, help="checkpoint combinato modello_inferenza*.pth")
    ap.add_argument("--stage1", default=None, help="in alternativa a --modello: modello_heatmap.pth separato")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split-csv", default="../split_val.csv")
    ap.add_argument("--aariz-path", default=EVAL_CONFIG["aariz_path"])
    ap.add_argument("--isbi-path", default=EVAL_CONFIG["isbi_path"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--tta", action="store_true", help="usa Test-Time Augmentation (predici_con_tta)")
    ap.add_argument("--mask", default=None,
                     help="override di REFINE_LANDMARK_MASK, lista di indici separati da virgola "
                          "(es. maschera Default a 15 landmark: '5,9,12,14,15,16,17,18,19,20,21,22,23,24,25'). "
                          "Se omesso usa la maschera corrente di src/landmark_stats.py (quella 'Tuned').")
    args = ap.parse_args()

    if args.mask:
        import evaluate_refine
        nuova_mask = set(int(x) for x in args.mask.split(","))
        evaluate_refine.REFINE_LANDMARK_MASK = nuova_mask
        print(f"REFINE_LANDMARK_MASK sovrascritta: {sorted(nuova_mask)} ({len(nuova_mask)} landmark)")

    device = scegli_device()

    config = dict(EVAL_CONFIG)
    config["aariz_path"] = args.aariz_path
    config["isbi_path"] = args.isbi_path

    if args.modello:
        stage1, stage2 = carica_modello_inferenza(args.modello, device)
    else:
        config["stage1_path"] = args.stage1
        stage1 = carica_stage1(config, device)
        stage2 = None
    stage1.eval()

    dataset = Datasets(aariz_path=config["aariz_path"], isbi_path=config["isbi_path"])

    split_df = pd.read_csv(args.split_csv)
    indici = costruisci_indici_esatti(dataset, split_df)
    print(f"Split esatto: {len(indici)}/{len(split_df)} campioni trovati e mappati su disco")

    val_ds = Subset(dataset, indici)
    sorgenti = [identifica_sorgente(dataset, idx) for idx in indici]

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
                             collate_fn=partial(collate_fn_con_dims, img_size=config["img_size"]))

    righe = []
    campione_idx = 0
    with torch.no_grad():
        for immagini, punti, mask, _, pixel_sizes, dims in val_loader:
            immagini = immagini.to(device)
            punti = punti.to(device)
            mask = mask.to(device)
            pixel_sizes = pixel_sizes.to(device)
            dims = dims.to(device)

            if args.tta:
                pred_coords, x_out = predici_con_tta(stage1, immagini, config)
                pred_coords = pred_coords.to(device)
            else:
                pred_raw, x_out = stage1(immagini)
                pred_coords = decodifica(pred_raw, config).to(device)

            B, N = mask.shape
            pred_coords_stage1 = pred_coords[:, :N, :]
            if stage2 is not None and x_out is not None:
                pred_coords_finali = applica_stage2(stage2, x_out, pred_coords_stage1, config, device)
            else:
                pred_coords_finali = pred_coords_stage1

            gt_old  = coords_norm_a_mm_vecchio(punti, pixel_sizes).cpu().numpy()
            gt_new  = coords_norm_a_mm_nuovo(punti, dims, pixel_sizes).cpu().numpy()
            s1_old  = coords_norm_a_mm_vecchio(pred_coords_stage1, pixel_sizes).cpu().numpy()
            s1_new  = coords_norm_a_mm_nuovo(pred_coords_stage1, dims, pixel_sizes).cpu().numpy()
            fin_old = coords_norm_a_mm_vecchio(pred_coords_finali, pixel_sizes).cpu().numpy()
            fin_new = coords_norm_a_mm_nuovo(pred_coords_finali, dims, pixel_sizes).cpu().numpy()
            mask_np = mask.cpu().numpy()

            for b in range(B):
                sorgente = sorgenti[campione_idx]
                for i in range(N):
                    righe.append(dict(
                        modello=args.tag, campione=campione_idx, sorgente=sorgente,
                        landmark_idx=i, landmark_nome=NOMI[i] if i < len(NOMI) else str(i),
                        valido=int(mask_np[b, i]),
                        gt_x_old=gt_old[b, i, 0], gt_y_old=gt_old[b, i, 1],
                        gt_x_new=gt_new[b, i, 0], gt_y_new=gt_new[b, i, 1],
                        pred_stage1_x_old=s1_old[b, i, 0], pred_stage1_y_old=s1_old[b, i, 1],
                        pred_stage1_x_new=s1_new[b, i, 0], pred_stage1_y_new=s1_new[b, i, 1],
                        pred_x_old=fin_old[b, i, 0], pred_y_old=fin_old[b, i, 1],
                        pred_x_new=fin_new[b, i, 0], pred_y_new=fin_new[b, i, 1],
                    ))
                campione_idx += 1

    df = pd.DataFrame(righe)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.append and os.path.exists(args.out):
        df = pd.concat([pd.read_csv(args.out), df], ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"Scritto {args.out} ({len(df)} righe, {campione_idx} campioni per '{args.tag}')")


if __name__ == "__main__":
    main()
