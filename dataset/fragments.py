"""The molecule list: ~200 OLED-like fragments, a held-out scaffold, and fixed splits.

Project Brief section 4, items 1 and 5. Molecules are built by attaching substituents to
OLED-relevant cores. Training-family cores (carbazole, dibenzofuran, triazine,
phenylpyridine, ...) give the train/validation/test molecules; a separate scaffold
(phenoxazine, a common TADF donor) gives 20 held-out molecules that no model sees in
training, to test transfer to a new scaffold.

Functions:
    attach              put substituents on a core's numbered attachment points
    enumerate_family    every mono- and symmetric di-substituted variant of a set of cores
    passes_filters      size, element, electron-count and MMFF checks
    select              reproducible random subset of a given size
    split_by_molecule   train/val/test split in which each molecule sits in exactly one set
    list_hash           SHA-256 of a sorted SMILES list, saved with the splits
"""
from __future__ import annotations

import hashlib
import random

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.warning")   # molzip warns about the [H] substituent; harmless

# Cores: attachment points are dummy atoms [*:1] and [*:2] at chemically common positions
# (for carbazole: N-9 and C-3; for symmetric cores, two equivalent positions).
TRAIN_CORES = {
    "carbazole":        "[*:1]n1c2ccccc2c2cc([*:2])ccc21",
    "dibenzofuran":     "[*:1]c1cccc2c1oc1ccc([*:2])cc12",
    "dibenzothiophene": "[*:1]c1cccc2c1sc1ccc([*:2])cc12",
    "triazine":         "[*:1]c1nc(-c2ccccc2)nc([*:2])n1",
    "phenylpyridine":   "[*:1]c1ccc(-c2ccc([*:2])cn2)cc1",
    "fluorene":         "[*:1]c1ccc2c(c1)C(C)(C)c1cc([*:2])ccc1-2",
    "pyrimidine":       "[*:1]c1cc([*:2])nc(-c2ccccc2)n1",
    "benzimidazole":    "[*:1]c1ccc2c(c1)nc([*:2])n2-c1ccccc1",
    "diphenylamine":    "[*:1]c1ccc(N(C)c2ccc([*:2])cc2)cc1",
}
HELDOUT_CORES = {
    "phenoxazine":      "[*:1]N1c2ccccc2Oc2cc([*:2])ccc21",
}

# Substituents: donors, acceptors and bulky groups typical of OLED materials.
SUBSTITUENTS = {
    "H": "[*:1][H]",
    "Me": "[*:1]C",
    "F": "[*:1]F",
    "CN": "[*:1]C#N",
    "OMe": "[*:1]OC",
    "CF3": "[*:1]C(F)(F)F",
    "tBu": "[*:1]C(C)(C)C",
    "NMe2": "[*:1]N(C)C",
    "Ph": "[*:1]c1ccccc1",
    "2-Py": "[*:1]c1ccccn1",
}

# Sites on a ring nitrogen take only carbon-bonded groups: N-F, N-OMe, N-CN, N-NMe2 and
# N-CF3 are unusual, often unstable, and not OLED-like.
N_SITES = {"carbazole": {1}, "phenoxazine": {1}}
N_SITE_SUBS = {"H", "Me", "tBu", "Ph", "2-Py"}

ALLOWED_ELEMENTS = {"H", "C", "N", "O", "F", "S"}
MAX_HEAVY_ATOMS = 25


def attach(core: str, sub1: str, sub2: str) -> str:
    """Join substituents to the core at [*:1] and [*:2]; return canonical SMILES.

    rdkit's molzip bonds atoms that carry the same dummy label; the substituent for site 2
    is relabelled from [*:1] to [*:2] first. Canonical SMILES makes symmetric duplicates
    (e.g. Me/F and F/Me on a symmetric core) identical strings, so they can be removed.
    """
    pieces = Chem.MolFromSmiles(f"{core}.{sub1}.{sub2.replace('[*:1]', '[*:2]')}")
    mol = Chem.molzip(pieces)
    mol = Chem.RemoveHs(mol)     # the explicit [H] from the "H" substituent
    return Chem.MolToSmiles(mol)


def enumerate_family(cores: dict[str, str], subs: dict[str, str], all_pairs: bool = False
                     ) -> list[dict]:
    """All variants with one substituent (other site H) or the same group on both sites.

    Ring-nitrogen sites (N_SITES) only take the carbon-bonded groups in N_SITE_SUBS.
    all_pairs=True uses every (site 1, site 2) combination instead; the held-out scaffold
    needs this to reach 20 molecules. Returns dicts {smiles, core, sub1, sub2}, unique by canonical SMILES. The parent core
    (H, H) is included once.
    """
    seen, out = set(), []
    for cname, core in cores.items():
        combos = [("H", "H")]
        combos += [(s, "H") for s in subs if s != "H"]
        combos += [("H", s) for s in subs if s != "H"]
        combos += [(s, s) for s in subs if s != "H"]
        if all_pairs:
            combos = [(s1, s2) for s1 in subs for s2 in subs]
        n_sites = N_SITES.get(cname, set())
        combos = [(s1, s2) for s1, s2 in combos
                  if (1 not in n_sites or s1 in N_SITE_SUBS)
                  and (2 not in n_sites or s2 in N_SITE_SUBS)]
        for s1, s2 in combos:
            smi = attach(core, subs[s1], subs[s2])
            if smi not in seen:
                seen.add(smi)
                out.append({"smiles": smi, "core": cname, "sub1": s1, "sub2": s2})
    return out


def passes_filters(smiles: str) -> tuple[bool, str]:
    """Check one candidate; return (ok, reason). Rejected candidates are logged, not lost.

    Rules: at most 25 heavy atoms; only H, C, N, O, F, S; an even number of electrons (so
    the neutral singlet and triplet and the cation doublet all exist); MMFF94 parameters
    available (needed by the structure step).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "unparsable"
    if mol.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        return False, f"{mol.GetNumHeavyAtoms()} heavy atoms"
    molh = Chem.AddHs(mol)
    elements = {a.GetSymbol() for a in molh.GetAtoms()}
    if not elements <= ALLOWED_ELEMENTS:
        return False, f"elements {sorted(elements - ALLOWED_ELEMENTS)}"
    if sum(a.GetAtomicNum() for a in molh.GetAtoms()) % 2:
        return False, "odd electron count"
    if not AllChem.MMFFHasAllMoleculeParams(molh):
        return False, "no MMFF94 parameters"
    return True, ""


def select(items: list[dict], n: int, seed: int) -> list[dict]:
    """Reproducible random subset of size n (all items if fewer), sorted by SMILES."""
    items = sorted(items, key=lambda d: d["smiles"])
    rng = random.Random(seed)
    chosen = rng.sample(items, n) if len(items) > n else list(items)
    return sorted(chosen, key=lambda d: d["smiles"])


def split_by_molecule(items: list[dict], fractions=(0.8, 0.1, 0.1), seed: int = 0
                      ) -> dict[str, list[dict]]:
    """Shuffle molecules once with a fixed seed and cut into train / val / test.

    Splitting by molecule (not by structure) means every geometry of a molecule lands in
    the same set, so test errors measure transfer to unseen molecules.
    """
    assert abs(sum(fractions) - 1) < 1e-9
    items = sorted(items, key=lambda d: d["smiles"])
    random.Random(seed).shuffle(items)
    n_train = round(fractions[0] * len(items))
    n_val = round(fractions[1] * len(items))
    return {"train": items[:n_train], "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:]}


def list_hash(smiles: list[str]) -> str:
    """SHA-256 of the sorted SMILES, one per line: a fingerprint of a molecule set."""
    return hashlib.sha256("\n".join(sorted(smiles)).encode()).hexdigest()
