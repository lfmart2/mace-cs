"""Tests for dataset/fragments.py.  Run:  pytest -q tests/test_fragments.py"""
import sys
from pathlib import Path

from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.fragments import (HELDOUT_CORES, N_SITE_SUBS, SUBSTITUENTS,  # noqa: E402
                               TRAIN_CORES, attach, enumerate_family, list_hash,
                               passes_filters, select, split_by_molecule)


def canon(smi):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi))


def test_attach_gives_known_molecules():
    """Core + H + H is the parent; N-phenyl on carbazole is N-phenylcarbazole."""
    assert attach(TRAIN_CORES["carbazole"], "[*:1][H]", "[*:1][H]") == \
        canon("c1ccc2c(c1)[nH]c1ccccc12")
    assert attach(TRAIN_CORES["carbazole"], SUBSTITUENTS["Ph"], "[*:1][H]") == \
        canon("c1ccc(cc1)-n1c2ccccc2c2ccccc21")


def test_enumeration_unique_and_valid():
    fam = enumerate_family(TRAIN_CORES, SUBSTITUENTS)
    smiles = [d["smiles"] for d in fam]
    assert len(smiles) == len(set(smiles))                       # no duplicates
    assert all(Chem.MolFromSmiles(s) is not None for s in smiles)
    assert all("*" not in s for s in smiles)                     # no dangling sites


def test_ring_nitrogen_only_gets_carbon_groups():
    fam = enumerate_family(TRAIN_CORES, SUBSTITUENTS)
    for d in fam:
        if d["core"] == "carbazole":
            assert d["sub1"] in N_SITE_SUBS
    assert not any(Chem.MolFromSmiles(d["smiles"]).HasSubstructMatch(
        Chem.MolFromSmarts("[n,N;R]-[F,O,$(C#N)]")) for d in fam)


def test_filters():
    assert passes_filters("c1ccc2c(c1)[nH]c1ccccc12")[0]
    assert not passes_filters("c1ccccc1Cl")[0]                   # Cl not allowed
    assert not passes_filters("C" * 26)[0]                       # too many heavy atoms
    assert not passes_filters("[CH3]")[0]                        # odd electron count


def test_select_and_split_are_reproducible_and_disjoint():
    fam = [d for d in enumerate_family(TRAIN_CORES, SUBSTITUENTS)
           if passes_filters(d["smiles"])[0]]
    a = split_by_molecule(select(fam, 180, 0), seed=0)
    b = split_by_molecule(select(list(reversed(fam)), 180, 0), seed=0)   # input order irrelevant
    for k in a:
        assert [d["smiles"] for d in a[k]] == [d["smiles"] for d in b[k]]
    sets = [{d["smiles"] for d in a[k]} for k in a]
    assert sum(map(len, sets)) == 180 == len(set.union(*sets))   # no molecule in two sets
    assert [len(a[k]) for k in ("train", "val", "test")] == [144, 18, 18]


def test_heldout_scaffold_not_in_training_family():
    fam = {d["smiles"] for d in enumerate_family(TRAIN_CORES, SUBSTITUENTS)}
    ho = {d["smiles"] for d in enumerate_family(HELDOUT_CORES, SUBSTITUENTS, all_pairs=True)}
    assert not fam & ho
    pat = Chem.MolFromSmarts("c1cccc2c1Oc1ccccc1N2")   # phenoxazine ring system
    assert not any(Chem.MolFromSmiles(s).HasSubstructMatch(pat) for s in fam)


def test_list_hash_order_independent():
    assert list_hash(["C", "O"]) == list_hash(["O", "C"]) != list_hash(["C", "N"])
