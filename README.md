# ACRD

Paper title and citation are pending author completion.
ACRD adapts a scene-text recognizer using a frozen high-resolution anchor, synthetic degradation and post-training weight interpolation.

BibTeX placeholder

    @article{acrd,
      title = {},
      author = {},
      journal = {},
      year = {},
      doi = {}
    }

## Environment

Python 3.10, PyTorch 2.7.1+cu118 and the installed versions recorded in requirements.txt.
Prepare an isolated environment and install the matching CUDA PyTorch build, then run

    python -m pip install -r requirements.txt

Only the necessary original crop geometry and derivative loss routines are included; upstream model architectures are supplied separately. Prepare reviewed PARSeq and KD-LTR source separately.
Original ACRD code uses Apache License 2.0. ABINet components and fine-tuned weights retain the original non-commercial license; see LICENSE_ABINET and NOTICE.md.
See data/README.md and weights/README.md for required assets.

## Reproduce Table 1 and Table 2

Run from the repository root. Fill configs/evaluation.example.json with public-data locations.
Output directories must be new. For PARSeq

    export UPSTREAM=/path/to/parseq
    export ANCHOR=/path/to/original_parseq.pt
    export TEXTZOOM=/path/to/TextZoom
    export EVALUATION=/path/to/evaluation.json
    bash scripts/reproduce_parseq.sh

For ABINet

    export UPSTREAM=/path/to/KD-LTR
    export ANCHOR=/path/to/original_abinet_tensor_only.pt
    bash scripts/reproduce_abinet.sh

Windows commands

    ./scripts/reproduce.ps1 -Recognizer parseq -Upstream /path/to/parseq -Anchor /path/to/original_parseq.pt -TextZoom /path/to/TextZoom -Evaluation /path/to/evaluation.json
    ./scripts/reproduce.ps1 -Recognizer abinet -Upstream /path/to/KD-LTR -Anchor /path/to/original_abinet_tensor_only.pt -TextZoom /path/to/TextZoom -Evaluation /path/to/evaluation.json

Each wrapper trains plain_ft, kd_only, deg_only and acrd, saves the last epoch and alpha=0.75 weights, and exports word predictions.
PARSeq seeds are 0–9, ABINet 0–4. Saved KD-LTR reproduction has three seeds.
A single-seed run is

    python -B scripts/train.py --config configs/parseq.json --upstream /path/to/parseq --anchor /path/to/original.pt --train /path/to/TextZoom/train1 /path/to/TextZoom/train2 --method acrd --seed 0 --output runs/acrd/0
    python -B scripts/interpolate.py --anchor /path/to/original.pt --student runs/acrd/0/last.pt --alpha .75 --output runs/acrd/0/alpha075.pt
    python -B scripts/evaluate.py --config configs/parseq.json --upstream /path/to/parseq --weights runs/acrd/0/alpha075.pt --datasets /path/to/evaluation.json --seed 0 --output runs/acrd/0/predictions.csv

Baselines use --method plain_ft, kd_only, deg_only, l2sp, lwf, replay, lora, plain_ft_perm, acrd_perm, kd_ltr_loss or kd_ltr_loss_degradation.
Plain FT + WI means plain_ft followed by interpolation.
Locked L2-SP lambda is 0.003 for PARSeq, 0.001 for ABINet.
LoRA has rank 8 and learning rate 0.0001.
Replay requires --replay labeled training LMDB directories and uses 64:64 sampling.
KD-LTR controls use the reviewed upstream loss implementation.
Only the main PARSeq pipeline received a short smoke run during release assembly; full baseline retraining was not performed.

## Protocol

PARSeq refine_iters=1. ABINet uses three language/fusion iterations.
TextZoom LR uses PIL bicubic 16x64 then 32x128. HR and external words directly resize to 32x128.
PARSeq normalizes to [-1,1]; ABINet to [0,1]. Scoring is lowercase alphanumeric exact-word matching.
Training uses all parameters, 10 epochs, constant AdamW, betas 0.9/0.999, weight decay 0.01, without warmup or clipping.
PARSeq encoder blocks 9–12 use 1e-4, remaining parameters use 2e-5, with FP16.
Only the last four encoder blocks are in train mode. ABINet uses 1e-4 and FP32, all modules in train mode.
Batch size is 64. The microbatch field controls accumulation.
Frozen teacher forwards use no_grad. Outputs are cached once before training by default (--cache-teacher); --no-cache-teacher computes the same frozen teacher function on demand. The objectives are mathematically equivalent. Floating-point kernels may introduce small numerical differences. CPU RAM holds the cache; no teacher cache is distributed.
Feature loss uses parameter-free LayerNorm and mean token cosine distance.
Logit loss is KL(teacher || student), temperature 2 and temperature-squared scaling.
The main OCR loss uses left-to-right teacher forcing. Six-permutation loss is a separate control.
ABINet OCR sums vision CE, mean language CE and mean fusion CE, weighted 1/1/1.
Synthetic degradation substitutes for real LR with probability 0.5, using the saved motion/Gaussian, resize, noise and JPEG implementation.
Interpolation includes floating BatchNorm statistics. Integer counters retain the student value.

Historical seed-0 main training measurements on RTX 4070 Laptop 8 GB
- PARSeq 232.703 seconds, 5525.447 MiB peak allocation.
- ABINet 936.406 seconds, 5674.628 MiB peak allocation.

## Results and statistics

results/ contains saved tables, intervals and compressed word-level correctness, with no images.
New evaluations write dataset, image_id, photo_id, seed, label, prediction and correct.
Bootstrap independently resamples seeds for each method, then shared words or photos, 10,000 times with seed 0.
Use --cluster for crop data.

    python -B scripts/bootstrap.py --left runs/acrd/0/predictions.csv --right runs/plain_ft/0/predictions.csv --datasets Easy Medium Hard --output runs/difference.json
    python -B scripts/make_figures.py --kind alpha --csv /path/to/tidy_alpha.csv --output runs/alpha.pdf

Plotting accepts tidy numeric CSVs. Published example images are omitted.
Appendix A describes exploratory unlabeled-image distillation; its code is excluded.
Equation references are annotated in the feature, logit, total-loss, degradation-selection and interpolation functions (Eq. (1)–(5)).

## Acknowledgments and upstream permissions

- PARSeq https://github.com/baudm/parseq — local LICENSE is Apache-2.0.
- ABINet https://github.com/FangShancheng/ABINet — local LICENSE carried by PARSeq states non-commercial use.
- KD-LTR https://github.com/csguoh/KD-LTR — local LICENSE.txt is Apache-2.0.
- TextZoom https://github.com/JasonBoy1/TextZoom

These license observations do not grant redistribution rights for third-party pretrained weights.
ABINet expects a tensor-only original anchor. All loaders use weights_only=True.
