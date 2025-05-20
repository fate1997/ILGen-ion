import sys

from moima.utils.evaluator.sascorer import calculateScore
from molops.emol import EMolContainer
from rdkit import Chem
from rdkit.Chem import Descriptors
from tqdm import tqdm
from typing import List, Union

sys.path.append('..')
from step1_ion_scorer.assign_score import ION_SCORER_PATH
from step1_ion_scorer.ion_scorer import IonScorer


def post_filter(
    smiles_list: List[str],
    scorer_path: str = ION_SCORER_PATH,
    is_cation: bool = True,
    as_mols: bool = True
) -> Union[List[str], List[Chem.Mol]]:
    """Post filter the generated ILs.
    
    Args:
        smiles_list (List[str]): The list of smiles to post filter.
        scorer_path (str): The path to the ion scorer.
        is_cation (bool): Whether to filter cationic ILs.
        as_mols (bool): Whether to return the filtered molecules.
    
    Returns:
        Union[List[str], List[Chem.Mol]]: The filtered list of smiles or molecules.
    """
    filtered_mols = []
    scorer = IonScorer.from_pickle(scorer_path)
    print('Initial number of molecules:', len(smiles_list))
    for smiles in tqdm(smiles_list, desc='Post Filtering'):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        sascore = calculateScore(mol)
        if sascore > 4:
            continue
        if Descriptors.NumRadicalElectrons(mol) > 0:
            continue
        charge = Chem.GetFormalCharge(mol)
        if (charge < 0 and is_cation) or (charge > 0 and not is_cation):
            continue
        if charge == 0:
            continue
        flag1 = False
        if is_cation:
            for atom in mol.GetAtoms():
                if atom.GetSymbol() == 'H' and atom.GetFormalCharge() > 0:
                    flag1 = True
                    break
        flag2 = False
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == 'C' and atom.GetFormalCharge() != 0:
                flag2 = True
                break
        if flag1 or flag2:
            continue
        emols = EMolContainer.from_smiles_list([smiles])
        ion_score = scorer(emols)[0]
        if ion_score < 0.5:
            continue
        if as_mols:
            filtered_mols.append(mol)
        else:
            filtered_mols.append(smiles)
    print('Number of molecules after filtering:', len(filtered_mols))
    return filtered_mols