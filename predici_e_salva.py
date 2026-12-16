"""
Esegue l'inferenza UNA SOLA VOLTA su un checkpoint (Stage1, o Stage1+Stage2
se disponibile) sul nostro test set Aariz+ISBI tenuto da parte (stesso
seed=42 di sempre), e salva landmark GT e predetti (in mm fisici, gia'
convertiti correttamente per-asse) per ogni campione in un CSV.

Tutte le analisi successive (misure cliniche, MRE/SDR su sottoinsiemi di
landmark, split ISBI ufficiale) leggono questo file invece di rilanciare
il modello — vedi analizza_predizioni.py.

Uso:
    python predici_e_salva.py --modello /path/a/modello_inferenza...pth \
        --out risultati/predizioni_v1.csv [--no-tta]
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
from src.model_refine import RefinementNet
from src.modello_inferenza import carica_modello_inferenza, scegli_device
from evaluate_refine import NOMI, carica_stage1
from evaluate_clinical_measures import (
    CONFIG, collate_fn_con_dims, predici_con_tta, applica_stage2, decodifica,
    coords_norm_a_mm,
)


def identifica_sorgente(dataset, idx):
    """aariz | isbi_training | isbi_test1 | isbi_test2 | tracciati, per un
    indice nel dataset combinato Aariz+ISBI(+Tracciati)."""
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
    ap.add_argument("--stage1", default=None, help="in alternativa a --modello: modello_heatmap.pth")
    ap.add_argument("--stage2", default=None, help="in alternativa a --modello: modello_refine.pth")
    ap.add_argument("--aariz-path", default=CONFIG["aariz_path"])
    ap.add_argument("--isbi-path", default=CONFIG["isbi_path"])
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = dict(CONFIG)
    config["aariz_path"] = args.aariz_path
    config["isbi_path"]  = args.isbi_path
    if args.no_tta:
        config["usa_tta"] = False

    device = scegli_device()
    print(f"Device: {device} | TTA: {config['usa_tta']}")

    if args.modello:
        stage1, stage2 = carica_modello_inferenza(args.modello, device)
    else:
        config["stage1_path"] = args.stage1
        stage1 = carica_stage1(config, device)
        stage2 = None
        if args.stage2 and os.path.exists(args.stage2):
            ckpt2 = torch.load(args.stage2, map_location=device, weights_only=False)
            stage2 = RefinementNet(num_landmarks=config["num_landmarks"],
                                    in_channels=ckpt2.get("in_channels", 240)).to(device)
            stage2.load_state_dict(ckpt2["model_state_dict"])
            print(f"Stage 2 caricato da {args.stage2}")
    stage1.eval()
    if stage2 is not None:
        stage2.eval()

    dataset = Datasets(aariz_path=config["aariz_path"], isbi_path=config["isbi_path"])
    n_val = int(len(dataset) * config["val_split"])
    _, val_ds = random_split(dataset, [len(dataset) - n_val, n_val],
                              generator=torch.Generator().manual_seed(42))
    sorgenti = [identifica_sorgente(dataset, idx) for idx in val_ds.indices]
    print(f"Campioni di validazione: {len(val_ds)}")

    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False,
                             num_workers=0, collate_fn=partial(collate_fn_con_dims, img_size=config["img_size"]))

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

            gt_mm      = coords_norm_a_mm(punti, dims, pixel_sizes).cpu().numpy()
            pred1_mm   = coords_norm_a_mm(pred_coords_stage1, dims, pixel_sizes).cpu().numpy()
            pred_mm    = coords_norm_a_mm(pred_coords_finali, dims, pixel_sizes).cpu().numpy()
            mask_np    = mask.cpu().numpy()

            for b in range(B):
                sorgente = sorgenti[campione_idx]
                for i in range(N):
                    righe.append(dict(
                        campione=campione_idx, sorgente=sorgente, landmark_idx=i,
                        landmark_nome=NOMI[i] if i < len(NOMI) else str(i),
                        valido=int(mask_np[b, i]),
                        gt_x=gt_mm[b, i, 0], gt_y=gt_mm[b, i, 1],
                        pred_stage1_x=pred1_mm[b, i, 0], pred_stage1_y=pred1_mm[b, i, 1],
                        pred_x=pred_mm[b, i, 0], pred_y=pred_mm[b, i, 1],
                    ))
                campione_idx += 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df = pd.DataFrame(righe)
    df.to_csv(args.out, index=False)
    print(f"Scritto {args.out} ({len(df)} righe, {campione_idx} campioni)")
    print(df.groupby("sorgente")["campione"].nunique())


if __name__ == "__main__":
    main()
