# DFT spot check of the GFN2-xTB labels on ChemCompute: step by step

**What this is.** A small check of label quality, added on 2026-12-14 (DECISIONS_LOG row 29,
a deviation: DFT was outside the Brief). For the **18 test molecules** (the whole test split,
so no hand-picking) we take each molecule's GFN2-xTB singlet minimum, run DFT single points in
the three states, and compare the **vertical IE** and **S–T gap** with the xTB values at the
same geometry. The models stay trained on xTB and nothing is retrained. What the check can
tell us: how far the xTB gaps that our models learned are from one DFT method, as an offset
and as a scatter around that offset (correlation and ranking). It does **not** make the models
DFT-quality, and the report must still never say "DFT accuracy" or "near-DFT".

**Method.** ωB97X-D3(BJ)/def2-SVP, density fitting (def2-universal-jkfit), RKS for the singlet,
UKS for the cation and triplet, with the open shells started from the singlet orbitals.
D3(BJ) depends only on geometry, so it cancels exactly in vertical differences. def2-SVP has
no diffuse functions, so the DFT IEs will be somewhat low (typically ~0.1–0.3 eV versus a
larger basis). That is acceptable for a spot check, and the report says so.

**Your laptop.** Step 1 is the only laptop step: it reads one file and takes seconds, so it does
not disturb the 80-epoch run. Everything else runs on ChemCompute.

**Files** (download from the thread): `dft_check_code.zip` with
`export_dft_inputs.py`, `dft_single_points.py`, `compare_dft_xtb.py`, `test_dft_check.py`.

---

## 0. Check the terms (5 minutes, before any job)

**Done 2026-12-14:** Fernando confirmed that the use is covered: access goes through Emory
resources, with permission from Francesco Evangelista. The text below is kept as a record.

ChemCompute publishes no terms page outside the login. Its public pages describe it as free
software "for undergraduate teaching and research" and say registration lets them "track usage
and obtain the resources needed". When you log in, read whatever terms or account conditions it
shows you, and check that a personal, non-commercial research project is allowed.
**Tell me what you find.** If it is unclear, the polite route is a short email to the maintainer
(the Quickstart PDF names Mark Perri, Sonoma State) describing the job size: about 54 single
points of 20–40 atoms. Whatever we use, the report will acknowledge ChemCompute, cite it, and
name the cluster.

## 1. Export the 18 geometries (laptop, WSL, ~10 seconds)

```bash
mkdir -p ~/mace-cs/dft_check
cd ~/mace-cs/dft_check
python -m zipfile -e /mnt/c/Users/<you>/Downloads/dft_check_code.zip .   # replace <you>
cd ~/mace-cs
conda activate mace-cs
python dft_check/export_dft_inputs.py --splits data/splits/test.extxyz --out dft_check/inputs
```
Expected: `data/splits/test.extxyz: 18 molecules` and `wrote 18 xyz files`.
Then pack what ChemCompute needs and put it where Windows can see it:
```bash
cd ~/mace-cs/dft_check
python -m zipfile -c dft_upload.zip inputs export_dft_inputs.py dft_single_points.py compare_dft_xtb.py test_dft_check.py
cp dft_upload.zip /mnt/c/Users/<you>/Downloads/
```
**Paste me** the output and `head -2 inputs/xyz/test_003.xyz`.

## 2. Open a terminal on ChemCompute's JupyterHub

Log in at chemcompute.org → **Use Jupyterhub**. JupyterHub has PySCF installed, and a
terminal lets the job keep running in the background. Upload `dft_upload.zip` (upload button
in the file browser), then open **New → Terminal**:
```bash
python -m zipfile -e dft_upload.zip dft_check && cd dft_check
python -c "import pyscf, numpy; print(pyscf.__version__, numpy.__version__)"
nproc; free -g
python -c "from pyscf.dispersion import dftd3; print('dispersion ok')" \
  || pip install --user pyscf-dispersion
```
**Paste me** the output (PySCF version, cores, memory). If `pip install` is not allowed, that
is fine: add `--no-dispersion` to the commands below (same IE and S–T gap, see the method
note above).

If the terminal is not available, or the session is too small (fewer than 4 cores or less than
8 GB RAM), stop and tell me. The other route is the **PySCF job page with a Delta GPU**
(GPU4PySCF), which would take minutes instead of hours. The script already uses the GPU when
one is present, but I need to see what that page accepts before we use it.

## 3. Run the tests there (~1 minute)

```bash
python -m pytest -q test_dft_check.py
```
Expected: `11 passed` (if dispersion is missing, 1–2 dispersion tests may fail; tell me).

## 4. One molecule first (~7 minutes on 4 cores)

```bash
OPENBLAS_NUM_THREADS=1 python dft_single_points.py inputs/xyz/test_003.xyz --out results --threads 4 --verbose 0
```
Expected: three lines ending `converged True`, ⟨S²⟩ about 0.81 for the cation and 2.05 for
the triplet. In the cloud test (on my regenerated copy of this geometry, 4 cores) it took
55 s, 137 s and 215 s, with E(singlet) = −609.73615 Eh. Your number should agree to about
1e-4 Eh if the geometry is the same. **Paste me** the three lines.

## 5. The full run (~3–6 hours on 4 cores, resumable)

Use the core count from step 2 for `--threads`:
```bash
OPENBLAS_NUM_THREADS=1 nohup python -u dft_single_points.py inputs/xyz/*.xyz --out results --threads 4 \
      --verbose 0 > dft_run.log 2>&1 &
tail -f dft_run.log            # Ctrl-C stops watching, not the job
```
Each finished state is saved at once as `results/<mol_id>_<state>.json`. If the session ends or
the job is killed, **rerun the same nohup line**: finished states are skipped (the singlet is
recomputed only to restart an open shell from its orbitals). Molecules go in file order, from
test_000 to test_017, largest about 39 atoms (~30 min).

Check progress any time: `ls results/*.json | wc -l` (54 = done).

## 6. Compare and bring the results home

```bash
python compare_dft_xtb.py --reference inputs/xtb_reference.json --results results \
       --out comparison
python -m zipfile -c dft_results.zip results comparison dft_run.log
```
Download `dft_results.zip`, then on the laptop:
```bash
cd ~/mace-cs/dft_check && python -m zipfile -e /mnt/c/Users/<you>/Downloads/dft_results.zip .
```
**Send me** `comparison/summary.md` (or upload the zip in the thread). I will check every
flagged molecule (unconverged SCF, or ⟨S²⟩ more than 0.1 above the exact value). They are
listed in the table and never removed without saying so. Then the numbers go to the report
thread (Limitations and the deviations table) and the code goes into the repo under
`dft_check/`, with the `results/` JSONs (small).

---

### What the numbers will mean (to read before the result arrives)

- **Vertical IE, raw xTB minus DFT:** expect a large positive offset. GFN2-xTB's raw ΔSCF IE
  is known to be ~4–5 eV too high (xtb's own IP mode adds an empirical shift that our labels
  do not have). The cloud test molecule gave +4.18 eV. The useful numbers are the **Pearson r /
  Spearman ρ** and the **MAE after removing the mean shift**. They say whether xTB orders and
  spaces the molecules like DFT, which is what a model trained on xTB can at best inherit.
- **S–T gap:** our xTB triplets have no spin polarization (tblite default, already a stated
  limitation). In the cloud test xTB was 0.83 eV *below* DFT (3.08 vs 3.91 eV). One molecule
  proves nothing; the 18 will show whether this is a systematic offset.
- **Scale and scope:** 18 molecules, one functional, one small basis, geometries at the xTB
  singlet minimum only (no distorted or MD geometries). It tests the reference labels, not the
  models.


### Note added 2026-12-14
On ChemCompute's JupyterHub, OpenBLAS (not built for OpenMP) warns "Detect OpenMP Loop and this application may hang". Setting `OPENBLAS_NUM_THREADS=1` removed the warning and made test_003 2.7× faster (2.5 min for 3 states, 4 cores), with energies identical to the cloud test to 1e-8 Eh (PySCF 2.13 there, 2.15 in the cloud).
