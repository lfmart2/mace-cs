# Foundation-model comparison: step-by-step on the laptop

You run every command yourself. Paste the outputs back to me when a step says **Paste me**.
Total time: about 1 h, most of it waiting for downloads. Running both models on all 38
molecules takes only a few minutes.

The D: drive (WSL) must be plugged in. The UMA environment takes about 3 GB and the two model
checkpoints add 0.4 GB for MACE-OMOL-0 plus the UMA small checkpoint (its size is not listed on the model page).

## 0. Ask for UMA access first (it can take a while to be approved)

1. Sign in at huggingface.co (create a free account if you have none).
2. Open https://huggingface.co/facebook/UMA, read the FAIR Chemistry License, and fill in the
   access form. It asks for your full legal name, date of birth and organisation (no
   acronyms), and **cannot be edited after you submit it**, so check it before you send it.
3. Create an access token at https://huggingface.co/settings/tokens: type "Fine-grained",
   with only "Read access to contents of all public gated repos you can access". Copy it
   somewhere safe. Do not paste it in this thread.

While you wait for approval, do steps 1 to 3.

## 1. Put the code into the repository

Download `foundation_check_code.zip` from the project files, then:

```bash
cd ~/mace-cs
python -m zipfile -e /mnt/c/Users/<you>/Downloads/foundation_check_code.zip foundation_check   # replace <you>
ls foundation_check
```
Expected: `README.md  UMA_SETUP_GUIDE.md  compare_foundation.py  predict_gaps.py  test_foundation_check.py`.

## 2. MACE-OMOL-0 in the existing mace-cs environment

Nothing to install. The first call downloads the 422 MB checkpoint to `~/.cache/mace/`.
The download message says the model is under the Academic Software License (non-commercial).

```bash
cd ~/mace-cs && conda activate mace-cs
python -c "from mace.calculators import mace_omol; mace_omol(device='cpu')" 2>&1 | grep -v -i warn
sha256sum ~/.cache/mace/MACE-omol-0-extra-large-1024.model
```
Expected checksum: `9b64b4fd5153ca578c694abc57806d8111050de6ff652e695c9b525bc4d36469`.

Run the tests (the MACE-OMOL-0 one runs a real molecule; the UMA one is skipped here):
```bash
python -m pytest foundation_check/test_foundation_check.py -v 2>&1 | tail -16
```
Expected: `12 passed, 1 skipped`.

Run all 38 molecules (about 2–4 min):
```bash
python foundation_check/predict_gaps.py --backend mace-omol --threads 8 \
    dft_check/inputs_all/xyz/*.xyz --out foundation_check/results/mace-omol 2>&1 | grep -v -i warn
```
**Paste me** the 38 lines. I ran the same thing in the cloud. Your numbers should match mine
to about 0.001 eV, which checks that the run reproduces.

## 3. Separate environment for UMA

fairchem-core 2.26 needs torch 2.13 and e3nn 0.5 or newer. The mace-cs env has torch 2.15 and
e3nn 0.4.4, so UMA gets its own env and mace-cs stays untouched. I tested exactly these
commands in the cloud (CPU-only torch from conda-forge, about 3 GB):

```bash
conda deactivate
conda create -n uma -c conda-forge python=3.12 "pytorch=2.13.*=cpu*" pip -y
conda activate uma
pip install fairchem-core==2.26.0 pytest
python -c "import torch, fairchem.core, e3nn; print(torch.__version__, fairchem.core.__version__, e3nn.__version__)"
```
Expected: `2.13.0 2.26.0 0.6.0`. pip also installs a few NVIDIA packages (cuda-python,
cutlass). They are unused on a CPU-only machine and harmless.

## 4. Log in to Hugging Face (after access is approved)

The page https://huggingface.co/facebook/UMA shows "You have been granted access" once you're approved.

```bash
conda activate uma
hf auth login          # paste the token when asked; answer "n" to the git credential question
```
(If `hf` is not found, use `huggingface-cli login`.)

## 5. Run UMA

```bash
cd ~/mace-cs && conda activate uma
python -m pytest foundation_check/test_foundation_check.py -v 2>&1 | tail -16
```
Expected: `12 passed, 1 skipped` (here the MACE test is skipped and the UMA test runs; the
first run downloads the checkpoint).

```bash
python foundation_check/predict_gaps.py --backend uma --threads 8 \
    dft_check/inputs_all/xyz/*.xyz --out foundation_check/results/uma 2>&1 | grep -v -i warn
```
**Paste me** the 38 lines.

## 6. Comparison

Either environment works (it needs only NumPy and matplotlib):

```bash
python foundation_check/compare_foundation.py \
    --reference dft_check/results/xtb_reference.json \
    --dft-results dft_check/results/dft --stability dft_check/results/stability \
    --pred MACE-OMOL-0=foundation_check/results/mace-omol \
    --pred UMA=foundation_check/results/uma \
    --out foundation_check/results/comparison
cd foundation_check/results && python -m zipfile -c /mnt/c/Users/<you>/Downloads/foundation_results.zip mace-omol uma comparison
```
**Upload** `foundation_results.zip` in the thread. I'll check it, write the findings and the
separate short report, and give you the commit commands (nothing gets pushed without your OK).
