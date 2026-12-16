"""
Confronta il modello con la letteratura sullo split ISBI 2015 UFFICIALE
(Test1Data: 150 immagini, Test2Data: 100 immagini), invece del nostro
split casuale Aariz+ISBI (R2: "evaluation on the standard ISBI split for a
direct benchmark comparison").

Attenzione metodologica: il training di questo progetto aggrega Aariz+ISBI
e ne estrae un 20% CASUALE come test — non rispetta i confini ufficiali
Test1/Test2, quindi alcune immagini ufficiali di Test1/Test2 potrebbero
essere finite nel training. Per non falsare il confronto, questo script
valuta SOLO le immagini che sono contemporaneamente:
  (a) nel nostro test set tenuto da parte (stesso seed=42 di sempre), e
  (b) nei range ufficiali Test1Data/Test2Data.
Il campione e' quindi piu' piccolo del Test1/Test2 ufficiale completo, ma
e' garantito non visto in training e confrontabile 1:1 (stessi 19 landmark
del dataset ISBI pubblico) con AFPF/Khalid/BCNN.

Uso:
    python evaluate_isbi_ufficiale.py --modello /path/a/modello_inferenza...pth [--no-tta]
"""
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from functools import partial

from src.datasets import Datasets
from src.dataset_isbi import IMG_SUBFOLDERS
from src.modello_inferenza import carica_modello_inferenza, scegli_device
from evaluate_clinical_measures import (
    CONFIG, collate_fn_con_dims, valuta, SDR_SOGLIE_MM,
)

LANDMARK_19_CLASSICI = list(range(19))


def identifica_subfolder_isbi(dataset, val_ds):
    """Per ogni indice di val_ds, determina se il campione sottostante
    appartiene a ISBI Test1Data, Test2Data, TrainingData o non e' ISBI
    (Aariz). Ritorna una lista parallela a val_ds con l'etichetta."""
    etichette = []
    for idx in val_ds.indices:
        if idx < dataset.len_aariz:
            etichette.append("aariz")
            continue
        isbi_idx = idx - dataset.len_aariz
        if isbi_idx >= dataset.len_isbi:
            etichette.append("tracciati")
            continue
        n, img_path = dataset.isbi.samples[isbi_idx]
        sub = next((nome for nome, rng in IMG_SUBFOLDERS if n in rng), "?")
        etichette.append(sub)
    return etichette


def mre_sdr_da_errori(errori_lm, indici):
    pool = [e for i in indici for e in errori_lm[i]]
    if not pool:
        return None
    mre = float(np.mean(pool))
    sdr = {s: float(np.mean([e < s for e in pool]) * 100) for s in SDR_SOGLIE_MM}
    return dict(n=len(pool), mre=mre, sdr=sdr)


def stampa(titolo, stats):
    print(f"\n{'='*55}\n{titolo}\n{'='*55}")
    if stats is None:
        print("nessun campione in questo sottoinsieme")
        return
    print(f"n={stats['n']} landmark | MRE={stats['mre']:.2f}mm")
    for s, v in stats['sdr'].items():
        print(f"  SDR@{s}mm: {v:.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modello", required=True)
    ap.add_argument("--aariz-path", default=CONFIG["aariz_path"])
    ap.add_argument("--isbi-path", default=CONFIG["isbi_path"])
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    config = dict(CONFIG)
    config["aariz_path"] = args.aariz_path
    config["isbi_path"]  = args.isbi_path
    if args.no_tta:
        config["usa_tta"] = False

    device = scegli_device()
    print(f"Device: {device} | TTA: {config['usa_tta']}")
    stage1, stage2 = carica_modello_inferenza(args.modello, device)

    dataset = Datasets(aariz_path=config["aariz_path"], isbi_path=config["isbi_path"])
    n_val = int(len(dataset) * config["val_split"])
    _, val_ds = random_split(dataset, [len(dataset) - n_val, n_val],
                              generator=torch.Generator().manual_seed(42))

    etichette = identifica_subfolder_isbi(dataset, val_ds)
    from collections import Counter
    print(f"Composizione del test set (n={len(val_ds)}): {dict(Counter(etichette))}")

    # Valutiamo direttamente solo i sottoinsiemi Test1Data/Test2Data
    # (filtrati dal nostro test set tenuto da parte) — nessun bisogno di
    # girare anche sull'intero val_ds.
    for nome_subset, nomi_cercati in [("Test1Data (ufficiale ISBI)", {"Test1Data"}),
                                       ("Test2Data (ufficiale ISBI)", {"Test2Data"})]:
        indici_subset = [val_ds.indices[i] for i, e in enumerate(etichette) if e in nomi_cercati]
        if not indici_subset:
            print(f"\n{nome_subset}: nessun campione del nostro test set cade in questo range "
                  f"(probabilmente finito nel training)")
            continue
        sub_ds = torch.utils.data.Subset(dataset, indici_subset)
        sub_loader = DataLoader(sub_ds, batch_size=config["batch_size"], shuffle=False,
                                 num_workers=0, collate_fn=partial(collate_fn_con_dims, img_size=config["img_size"]))
        _, errori_lm_sub = valuta(stage1, stage2, sub_loader, device, config)
        stats = mre_sdr_da_errori(errori_lm_sub, LANDMARK_19_CLASSICI)
        stampa(f"{nome_subset} — n immagini={len(sub_ds)}", stats)


if __name__ == "__main__":
    main()
