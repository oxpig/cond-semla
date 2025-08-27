# simplified_eval.py

import argparse
import logging
from pathlib import Path
from typing import Dict, Union, Optional

import pandas as pd
from rdkit.Chem import Crippen, MolFromMolBlock, SDMolSupplier, SanitizeMol, RemoveAllHs
from rdkit.Chem.rdMolDescriptors import CalcNumRotatableBonds
from rdkit.Chem.rdmolops import AddHs, GetMolFrags
from rdkit.rdBase import LogToPythonLogger
from rich.logging import RichHandler
from rich.progress import track

import warnings
warnings.filterwarnings("ignore")

from tools import (
    compute_ghose_filter,
    compute_lipinski_score,
    compute_logp,
    compute_posebusters_validity,
    compute_qed_score,
    compute_sa_score,
    compute_smiles,
    compute_weight,
    count_radicals,
    count_rings,
    compute_sucos,
    protect_from_segmentation_fault,
)

def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(message)s", handlers=[RichHandler(rich_tracebacks=True)])
    logger = logging.getLogger("rdkit")
    logger.setLevel(level)
    logger.addHandler(RichHandler(rich_tracebacks=True))
    logger.removeHandler(logger.handlers[0])
    LogToPythonLogger()

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("predicted", type=Path)
    parser.add_argument("--output", "-o", type=Path)
    parser.add_argument("--n", "-n", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--reference_sdf", type=Path, default=None)
    parser.add_argument("--nopb", action="store_false")
    return parser.parse_args()

def evaluate_one(block: str, pb: bool = True, reference_mol: Optional = None) -> Dict[str, Union[float, int, str]]:
    """Evaluate one molecule."""

    results = {}
    results["name"] = block.split("\n", 2)[0]
    results["loads"] = pd.NA
    results["sanitizes"] = pd.NA
    results["connected"] = pd.NA
    results["all_hydrogens"] = pd.NA
    results["no_radicals"] = pd.NA
    results["errorfree"] = pd.NA

    try:
        mol = MolFromMolBlock(block, sanitize=False, removeHs=False, strictParsing=False)
        assert mol is not None
        results["loads"] = True
    except Exception as e:
        results["error"] = str(e).replace("\n", " ")
        return results

    try:
        mol = MolFromMolBlock(block, sanitize=False, removeHs=False, strictParsing=False)
        mol.RemoveAllConformers()
        SanitizeMol(mol, catchErrors=False)
        results["sanitizes"] = True
        results["all_hydrogens"] = (AddHs(mol).GetNumAtoms() - mol.GetNumAtoms()) == 0
        results["no_radicals"] = count_radicals(mol) == 0
        results["connected"] = len(GetMolFrags(mol, asMols=False, sanitizeFrags=False)) == 1
    except Exception as e:
        results["error"] = str(e).replace("\n", " ")
        return results

    try:
        # most RDKit functions assume that Hydrogens are implicit
        mol = MolFromMolBlock(block, sanitize=False, removeHs=False, strictParsing=False)
        SanitizeMol(mol, catchErrors=False)
        mol = RemoveAllHs(mol)
        results["sa"] = compute_sa_score(mol)
        results["sa_normalized"] = results["sa"] / mol.GetNumHeavyAtoms()
        results["qed"] = compute_qed_score(mol)
        results["logp"] = compute_logp(mol)
        results["lipinski"] = compute_lipinski_score(mol)
        results["ghose"] = compute_ghose_filter(mol)
        results["refractivity"] = Crippen.MolMR(mol)
        results["num_heavy"] = mol.GetNumHeavyAtoms()
        results["num_total"] = mol.GetNumAtoms()
        results["weight"] = compute_weight(mol)
        results["num_rings"] = mol.GetRingInfo().NumRings()
        results["num_torsions"] = CalcNumRotatableBonds(mol)  # uses default values
        results["ring_size_count"] = count_rings(mol)
        results["smiles"] = compute_smiles(mol)
        # results["num_stero_centers"] = mol.GetNumStereoCenters()
    except Exception as e:
        results["error"] = str(e).replace("\n", " ")
        return results

    if pb:
        try:
            mol = MolFromMolBlock(block, sanitize=False, removeHs=False, strictParsing=False)
            protect_from_segmentation_fault(mol)
            posebuster_results = compute_posebusters_validity(mol)
            results = posebuster_results | results
        except Exception as e:
            results["error"] = str(e).replace("\n", " ")
            return results

    results["errorfree"] = True
    return results

def main():
    args = parse_arguments()
    setup_logging()
    with open(args.predicted) as f:
        mol_blocks = f.read().split("$$$$\n")

    mol_blocks = [b for b in mol_blocks if b.strip()]
    if args.n:
        mol_blocks = mol_blocks[:args.n]

    reference_mol = None
    if args.reference_sdf:
        for m in SDMolSupplier(str(args.reference_sdf)):
            if m is not None:
                reference_mol = m
                break

    results = []
    for i, block in track(enumerate(mol_blocks), total=len(mol_blocks), description="Evaluating molecules"):
        block = f"molblock_{i:07d}\n" + block.split("\n", 1)[-1]
        result = evaluate_one(block, pb=args.nopb, reference_mol=reference_mol)
        results.append(result)

    df = pd.DataFrame(results)
    if args.debug:
        print(df)
    else:
        out = args.output or args.predicted.with_suffix(".csv")
        df.to_csv(out, index=False)

if __name__ == "__main__":
    main()
