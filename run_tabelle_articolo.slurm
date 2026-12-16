#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Per-point CSVs of every evaluation set + all the paper tables, for an
# already trained experiment (Stage 1 + Stage 2 checkpoints in DIR):
#   analisi_stage2.py on validation, test_aariz, test_isbi1, test_isbi2, unife
#   (one row per image and landmark: errors, uncertainties, Stage 2 shifts,
#   field of view), then tabelle_articolo.py (no GPU) on all of them.
#
#   mkdir -p logs && sbatch --export=ALL,DIR=esperimenti_crop/probabilistic run_tabelle_articolo.slurm
#
# Output in DIR: analisi_stage2[_<set>].csv / .log, tabelle_articolo.log and
# the folder tabelle_articolo/ (one CSV per table).
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=ceph_tabelle
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=boost_usr_prod
#SBATCH --account=IscrC_NESY
#SBATCH --exclude=lrdn0132
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

DIR="${DIR:-esperimenti_crop/probabilistic}"
for f in modello_heatmap.pth modello_refine.pth; do
    [ -f "$DIR/$f" ] || { echo "ERROR: $DIR/$f not found"; exit 1; }
done
[ -f leonardo_env.sh ] || { echo "ERROR: leonardo_env.sh not found: run  bash setup_leonardo.sh  first"; exit 1; }
source leonardo_env.sh
module purge
module load "$PY_MODULE"
source "$VENV/bin/activate"
export HF_HUB_CACHE HF_HUB_OFFLINE=1

echo "Per-point analysis of $DIR — $(date)"
for INSIEME in validation test_aariz test_isbi1 test_isbi2 unife; do
    SUFF=$([ "$INSIEME" = validation ] && echo "" || echo "_$INSIEME")
    echo "== $INSIEME — $(date)"
    python analisi_stage2.py --dir "$DIR" --insieme "$INSIEME" 2>&1 | tee "$DIR/analisi_stage2${SUFF}.log"
done
python tabelle_articolo.py --dir "$DIR" --salva "$DIR/tabelle_articolo" 2>&1 | tee "$DIR/tabelle_articolo.log"
echo "Done — $(date)"
