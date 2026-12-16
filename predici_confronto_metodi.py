"""
Esegue UNA SOLA inferenza per modello (checkpoint combinato modello_inferenza*.pth)
sul test set Aariz+ISBI tenuto da parte (stesso seed=42 di sempre), usando le
statistiche di Stage 2 corrette (src/landmark_stats.py, src/model_refine.py
= commit b553746, non modificate da questa sessione), e salva nello stesso
CSV, per ogni landmark/campione:
  - le coordinate GT e predette (Stage1-only e Stage1+2)
  - convertite in mm con ENTRAMBI i metodi:
      "vecchio"  = evaluate_refine.py: costante larghezza_orig_px=2400 per
                   tutti i campioni (quella usata per i numeri gia'
                   pubblicati nel paper)
      "nuovo"    = evaluate_clinical_measures.py: larghezza/altezza reali
                   di ogni campione (isotropo, corretto)

Cosi' per ogni modello serve una sola passata di inferenza (Stage1 viene
comunque calcolato prima di Stage2), e tutte le analisi successive (diff
Stage1 vs Stage1+2, vecchio vs nuovo metodo) si fanno dal CSV.

Uso:
    python predici_confronto_metodi.py --modello /path/a/modello_inferenza_v1...pth \
        --tag v1 --out risultati/confronto_v0_v1.csv [--append]
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split
from functools import partial

from src.datasets import Datasets
from src.dataset_isbi import IMG_SUBFOLDERS
from src.modello_inferenza import carica_modello_inferenza, scegli_device
from src.model_refine import RefinementNet
from evaluate_refine import NOMI, predici_con_tta, applica_stage2, decodifica, carica_stage1, CONFIG as EVAL_CONFIG
from evaluate_clinical_measures import collate_fn_con_dims

LARGHEZZA_ORIG_PX = EVAL_CONFIG["larghezza_orig_px"]  # 2400, costante usata dal metodo vecchio


def identifica_sorgente(dataset, idx):
    if idx < dataset.len_aariz:
        return "aariz"
    isbi_idx = idx - dataset.len_aariz
    if isbi_idx >= dataset.len_isbi:
        return "tracciati"
    n, _ = dataset.isbi.samples[isbi_idx]
    sub = next((nome for nome, rng in IMG_SUBFOLDERS if n in rng), "?")
    return {"TrainingData": "isbi_training", "Test1Data": "isbi_test1",
            "Test2Data": "isbi_test2"}.get(sub, "isbi_?")


def coords_norm_a_mm_nuovo(coords_norm, dims, pixel_sizes):
    """Metodo nuovo: larghezza/altezza reali per-campione (isotropo, corretto)."""
    out = coords_norm.clone()
    out[:, :, 0] = coords_norm[:, :, 0] * dims[:, 0:1] * pixel_sizes.unsqueeze(1)
    out[:, :, 1] = coords_norm[:, :, 1] * dims[:, 1:2] * pixel_sizes.unsqueeze(1)
    return out


def coords_norm_a_mm_vecchio(coords_norm, pixel_sizes):
    """Metodo vecchio (evaluate_refine.py): costante larghezza_orig_px=2400
    per TUTTI i campioni, indipendentemente dalle dimensioni reali."""
    mm = (LARGHEZZA_ORIG_PX * pixel_sizes).unsqueeze(1)  # (B, 1)
    out = coords_norm.clone()
    out[:, :, 0] = coords_norm[:, :, 0] * mm
    out[:, :, 1] = coords_norm[:, :, 1] * mm
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", default=None, help="checkpoint combinato modello_inferenza*.pth")
    ap.add_argument("--stage1", default=None, help="in alternativa a --modello: modello_heatmap.pth separato")
    ap.add_argument("--stage2", default=None, help="in alternativa a --modello: modello_refine.pth separato (opzionale)")
    ap.add_argument("--tag", required=True, help="etichetta modello da scrivere nel CSV (es. v0, v1)")
    ap.add_argument("--aariz-path", default=EVAL_CONFIG["aariz_path"])
    ap.add_argument("--isbi-path", default=EVAL_CONFIG["isbi_path"])
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true", help="accoda al CSV esistente invece di sovrascriverlo")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--mask", default=None,
                     help="override di REFINE_LANDMARK_MASK, lista di indici landmark separati da virgola "
                          "(es. '5,9,12,14,15,16,17,18,19,20,21,22,23,24,25' per la maschera 'Default' a 15 landmark "
                          "del paper). Se omesso usa la maschera corrente di src/landmark_stats.py (quella 'Tuned').")
    args = ap.parse_args()

    if args.mask:
        import evaluate_refine
        nuova_mask = set(int(x) for x in args.mask.split(","))
        evaluate_refine.REFINE_LANDMARK_MASK = nuova_mask
        print(f"REFINE_LANDMARK_MASK sovrascritta: {sorted(nuova_mask)} ({len(nuova_mask)} landmark)")

    config = dict(EVAL_CONFIG)
    config["aariz_path"] = args.aariz_path
    config["isbi_path"] = args.isbi_path
    if args.no_tta:
        config["usa_tta"] = False

    device = scegli_device()

    if args.modello:
        print(f"Device: {device} | TTA: {config['usa_tta']} | modello: {args.tag} ({args.modello})")
        stage1, stage2 = carica_modello_inferenza(args.modello, device)
    else:
        print(f"Device: {device} | TTA: {config['usa_tta']} | modello: {args.tag} "
              f"(stage1={args.stage1}, stage2={args.stage2})")
        config["stage1_path"] = args.stage1
        stage1 = carica_stage1(config, device)
        stage2 = None
        if args.stage2 and os.path.exists(args.stage2):
            ckpt2 = torch.load(args.stage2, map_location=device, weights_only=False)
            in_channels = ckpt2.get("in_channels", 240)
            stage2 = RefinementNet(num_landmarks=config["num_landmarks"], in_channels=in_channels).to(device)
            stage2.load_state_dict(ckpt2["model_state_dict"])
            print(f"Stage 2 caricato da {args.stage2} (in_ch={in_channels}, epoch={ckpt2.get('epoca','?')})")
    stage1.eval()
    if stage2 is not None:
        stage2.eval()

    dataset = Datasets(aariz_path=config["aariz_path"], isbi_path=config["isbi_path"])
    n_val = int(len(dataset) * config["val_split"])
    _, val_ds = random_split(dataset, [len(dataset) - n_val, n_val],
                              generator=torch.Generator().manual_seed(42))
    sorgenti = [identifica_sorgente(dataset, idx) for idx in val_ds.indices]
    print(f"Campioni di validazione: {len(val_ds)}")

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

            if config.get("usa_tta", True):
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

            gt_old     = coords_norm_a_mm_vecchio(punti, pixel_sizes).cpu().numpy()
            gt_new     = coords_norm_a_mm_nuovo(punti, dims, pixel_sizes).cpu().numpy()
            s1_old     = coords_norm_a_mm_vecchio(pred_coords_stage1, pixel_sizes).cpu().numpy()
            s1_new     = coords_norm_a_mm_nuovo(pred_coords_stage1, dims, pixel_sizes).cpu().numpy()
            fin_old    = coords_norm_a_mm_vecchio(pred_coords_finali, pixel_sizes).cpu().numpy()
            fin_new    = coords_norm_a_mm_nuovo(pred_coords_finali, dims, pixel_sizes).cpu().numpy()
            mask_np    = mask.cpu().numpy()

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
        df_esistente = pd.read_csv(args.out)
        df = pd.concat([df_esistente, df], ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"Scritto {args.out} ({len(df)} righe totali, {campione_idx} campioni per '{args.tag}')")


if __name__ == "__main__":
    main()
