"""
Genera alcune immagini di esempio dal set di validazione con landmark
ground-truth (verde) e predetti dalla rete (rosso) sovrapposti, piu' le
polilinee usate per un sottoinsieme delle misure cliniche (SNA/SNB/ANB,
piano mandibolare, overjet) e i relativi valori GT/predetto/errore.

Serve a vedere concretamente, caso per caso, come un errore di
localizzazione del landmark si traduce (o non si traduce) in un errore
sulla misura clinica derivata.

Uso:
    python genera_esempi_visivi.py \
        --stage1 ../model_no_unife/modello_heatmap.pth \
        --stage2 ../model_no_unife/modello_refine.pth \
        --n 6 --out-dir esempi_misure/
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from PIL import Image, ImageDraw, ImageFont

from src.datasets import Datasets
from src.model_refine import RefinementNet
from src.cephalometric_measures import (
    compute_measures, MEASURE_UNITS, S, N, A, B, GO, GN, UIT, LIT,
)
from evaluate_refine import CONFIG as EVAL_CONFIG, carica_stage1, predici_con_tta, applica_stage2, decodifica, NOMI

CONFIG = dict(EVAL_CONFIG)

# Sottoinsieme di misure annotate per esteso sull'immagine (per non affollarla)
MISURE_DA_MOSTRARE = ["SNA", "SNB", "ANB", "SN-MP (S-N/Go-Gn, piano mandibolare)",
                       "U1-L1 (interincisale)"]

# Polilinee da disegnare (indici dei landmark), una per ciascun set di punti
CATENE = {
    "SNA/SNB/ANB": [S, N, A, B],
    "Piano mandibolare": [GO, GN],
    "U1-L1": [UIT, LIT],
}

COLORE_GT   = (0, 200, 0)
COLORE_PRED = (230, 30, 30)
RAGGIO_FRAZ = 1 / 220   # raggio dei marker come frazione del lato minore immagine


def carica_font(size):
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def disegna_catena(draw, coords, mask, indici, colore, larghezza):
    pts = [tuple(coords[i]) for i in indici if mask[i]]
    if len(pts) >= 2:
        draw.line(pts, fill=colore, width=larghezza)


def disegna_landmark(draw, coords, mask, colore, r):
    for i in range(coords.shape[0]):
        if not mask[i]:
            continue
        x, y = coords[i]
        draw.ellipse([x - r, y - r, x + r, y + r], outline=colore, width=max(2, r // 4))


def coords_a_mm(coords_px, pixel_size):
    """Converte coordinate in pixel nativi dell'immagine (gia' un'unica
    griglia isotropa, stesso pixel_size per x e y) in mm fisici."""
    return coords_px * pixel_size


def process_sample(stage1, stage2, img, pts, mask, pixel_size, config, device):
    """
    img: (1, H, W) tensor grayscale in [0,1]. pts: (26,2) coordinate pixel
    originali (ground truth). mask: (26,). pixel_size: scalare mm/px.
    Ritorna (immagine_pil, pred_px (26,2), misure_gt, misure_pred, mre_mm).
    """
    h_orig, w_orig = img.shape[1], img.shape[2]
    img_r = F.interpolate(img.unsqueeze(0), size=(config["img_size"], config["img_size"]),
                           mode='bilinear', align_corners=False).to(device)

    with torch.no_grad():
        if config.get("usa_tta", True):
            pred_norm, x_out = predici_con_tta(stage1, img_r, config)
        else:
            pred_raw, x_out = stage1(img_r)
            pred_norm = decodifica(pred_raw, config)
        pred_norm = pred_norm[:, :pts.shape[0], :]
        if stage2 is not None and x_out is not None:
            pred_norm = applica_stage2(stage2, x_out, pred_norm, config, device)

    pred_norm = pred_norm[0].cpu().numpy()
    pred_px = pred_norm.copy()
    pred_px[:, 0] *= w_orig
    pred_px[:, 1] *= h_orig

    gt_mm   = coords_a_mm(pts.numpy(), pixel_size)
    pred_mm = coords_a_mm(pred_px,     pixel_size)
    mask_np = mask.numpy()

    misure_gt   = compute_measures(gt_mm,   mask_np)
    misure_pred = compute_measures(pred_mm, mask_np)

    errori = np.sqrt(((gt_mm - pred_mm) ** 2).sum(axis=1))
    mre_mm = float(np.mean(errori[mask_np == 1])) if mask_np.sum() > 0 else None

    img_np = (img.squeeze(0).numpy() * 255).clip(0, 255).astype(np.uint8)
    img_pil = Image.fromarray(img_np, mode="L").convert("RGB")

    return img_pil, pred_px, mask_np, misure_gt, misure_pred, mre_mm


def annota_immagine(img_pil, pts_gt, pred_px, mask_np, misure_gt, misure_pred, mre_mm):
    draw = ImageDraw.Draw(img_pil)
    lato_min = min(img_pil.size)
    r = max(4, int(lato_min * RAGGIO_FRAZ))

    for nome, indici in CATENE.items():
        disegna_catena(draw, pts_gt.numpy(), mask_np, indici, COLORE_GT, max(2, r // 2))
        disegna_catena(draw, pred_px, mask_np, indici, COLORE_PRED, max(2, r // 2))

    disegna_landmark(draw, pts_gt.numpy(), mask_np, COLORE_GT, r)
    disegna_landmark(draw, pred_px, mask_np, COLORE_PRED, r)

    font = carica_font(max(16, lato_min // 55))
    righe = ["Verde = ground truth   Rosso = predetto dalla rete",
             f"MRE landmark (campione): {mre_mm:.2f} mm" if mre_mm is not None else ""]
    for nome in MISURE_DA_MOSTRARE:
        gv, pv = misure_gt.get(nome), misure_pred.get(nome)
        if gv is None or pv is None:
            righe.append(f"{nome}: n/d")
            continue
        unita = "°" if MEASURE_UNITS[nome] == "deg" else "mm"
        righe.append(f"{nome}: GT={gv:.1f}{unita}  pred={pv:.1f}{unita}  (err {pv-gv:+.1f}{unita})")

    pad = 10
    larghezza_box = max(draw.textbbox((0, 0), riga, font=font)[2] for riga in righe if riga) + 2 * pad
    altezza_riga = font.size + 6
    altezza_box = altezza_riga * len([r for r in righe if r]) + 2 * pad
    draw.rectangle([0, 0, larghezza_box, altezza_box], fill=(0, 0, 0, 160))
    y = pad
    for riga in righe:
        if not riga:
            continue
        draw.text((pad, y), riga, fill=(255, 255, 255), font=font)
        y += altezza_riga
    return img_pil


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1", default=CONFIG["stage1_path"])
    ap.add_argument("--stage2", default=CONFIG["stage2_path"])
    ap.add_argument("--aariz-path", default=CONFIG["aariz_path"])
    ap.add_argument("--isbi-path", default=CONFIG["isbi_path"])
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--n", type=int, default=6, help="numero di esempi da generare")
    ap.add_argument("--indici", type=int, nargs="*", default=None,
                     help="indici espliciti nel set di validazione da usare, invece dei primi --n")
    ap.add_argument("--out-dir", default="esempi_misure")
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
    stage1 = carica_stage1(config, device)

    stage2 = None
    if os.path.exists(config["stage2_path"]):
        ckpt2 = torch.load(config["stage2_path"], map_location=device, weights_only=False)
        stage2 = RefinementNet(num_landmarks=config["num_landmarks"],
                                in_channels=ckpt2.get("in_channels", 240)).to(device)
        stage2.load_state_dict(ckpt2["model_state_dict"])
        stage2.eval()

    dataset = Datasets(aariz_path=config["aariz_path"], isbi_path=config["isbi_path"])
    n_val = int(len(dataset) * config["val_split"])
    _, val_ds = random_split(dataset, [len(dataset) - n_val, n_val],
                              generator=torch.Generator().manual_seed(42))

    indici = args.indici if args.indici else list(range(args.n))
    os.makedirs(args.out_dir, exist_ok=True)

    for k, idx in enumerate(indici):
        img, pts, mask, _, pixel_size = val_ds[idx]
        img_pil, pred_px, mask_np, misure_gt, misure_pred, mre_mm = process_sample(
            stage1, stage2, img, pts, mask, pixel_size.item(), config, device)
        img_pil = annota_immagine(img_pil, pts, pred_px, mask_np, misure_gt, misure_pred, mre_mm)
        path = os.path.join(args.out_dir, f"esempio_{k:02d}_idx{idx}.png")
        img_pil.save(path)
        print(f"Salvato {path}  (MRE landmark: {mre_mm:.2f} mm)" if mre_mm is not None else f"Salvato {path}")


if __name__ == "__main__":
    main()
