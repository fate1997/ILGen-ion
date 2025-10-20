import argparse
import os
import pathlib
import pickle
import sys
from typing import List, Union

import numpy as np
from moima.pipeline.vae_pipe import VAEPipe
from molops.descriptors import get_descriptors
from molops.emol import EMolContainer
from rdkit import Chem
from tqdm import tqdm

REPO_PATH = pathlib.Path(__file__).parent.parent
sys.path.append(str(REPO_PATH))
from step1_ion_scorer.ion_scorer import IonScorer
from step4_IL_generation.post_filter import post_filter
from step4_IL_generation.synthesis_filter import SynthesisFilter

OUTPUT_DIR = pathlib.Path(__file__).parent / 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def combine_ions(
    cations: Union[List[str], List[Chem.Mol]],
    anions: Union[List[str], List[Chem.Mol]]
) -> List[str]:
    """Combine cations and anions to form ILs.
    
    Args:
        cations (Union[List[str], List[Chem.Mol]]): The list of cations.
        anions (Union[List[str], List[Chem.Mol]]): The list of anions.
    
    Returns:
        List[str]: The list of ILs.
    """
    combined_ions = []
    for cation in cations:
        for anion in anions:
            cation_smiles = cation
            anion_smiles = anion
            if not isinstance(cation, str):
                cation_smiles = Chem.CanonSmiles(Chem.MolToSmiles(cation))
            if not isinstance(anion, str):
                anion_smiles = Chem.CanonSmiles(Chem.MolToSmiles(anion))
            combined_ions.append(cation_smiles + '.' + anion_smiles)
    return combined_ions


def generate_ils(
    cation_pipe_path: str,
    anion_pipe_path: str,
    num_ions: int,
    max_num_ions: int,
    cation_scorer_path: str,
    anion_scorer_path: str,
    mp_model_path: str,
    force_sample: bool = False,
    top_n: int=1000,
    check_precursor: bool = False
):
    finalized_exists = (
        os.path.exists(OUTPUT_DIR / 'finalized_cations.txt') and 
        os.path.exists(OUTPUT_DIR / 'finalized_anions.txt')
    )
    
    if force_sample or not finalized_exists:
        
        synthesis_filter = SynthesisFilter()
        
        # Generate cations and anions
        cation_pipe = VAEPipe.from_pretrained(cation_pipe_path, is_training=False)
        anion_pipe = VAEPipe.from_pretrained(anion_pipe_path, is_training=False)
        sampled_cations = cation_pipe.sample(num_ions, label=1)
        sampled_anions = anion_pipe.sample(num_ions, label=1)
        
        # Filter cations and anions initially
        filtered_cations = post_filter(sampled_cations, cation_scorer_path, is_cation=True)
        filtered_anions = post_filter(sampled_anions, anion_scorer_path, is_cation=False)
        with open(OUTPUT_DIR / 'filtered_cations.txt', 'w') as f:
            for cation in filtered_cations:
                f.write(Chem.MolToSmiles(cation) + '\n')
        with open(OUTPUT_DIR / 'filtered_anions.txt', 'w') as f:
            for anion in filtered_anions:
                f.write(Chem.MolToSmiles(anion) + '\n')
        
        # Filter cations and anions according to synthesis feasibility
        if check_precursor:
            finalized_cations = []
            for cation in tqdm(filtered_cations, desc='Synthesis filter for cations'):
                flag_cation = synthesis_filter.filter_cation(cation)
                if flag_cation:
                    with open(OUTPUT_DIR / 'finalized_cations.txt', 'a') as f:
                        f.write(Chem.MolToSmiles(cation) + '\n')
                    finalized_cations.append(cation)

            finalized_anions = []
            for anion in tqdm(filtered_anions, desc='Synthesis filter for anions'):
                flag_anion = synthesis_filter.filter_anion(anion)
                if flag_anion:
                    with open(OUTPUT_DIR / 'finalized_anions.txt', 'a') as f:
                        f.write(Chem.MolToSmiles(anion) + '\n')
                    finalized_anions.append(anion)
        else:
            finalized_cations = filtered_cations
            finalized_anions = filtered_anions
    else:
        with open(OUTPUT_DIR / 'finalized_cations.txt', 'r') as f:
            finalized_cations = [line.strip() for line in f.readlines()]
        with open(OUTPUT_DIR / 'finalized_anions.txt', 'r') as f:
            finalized_anions = [line.strip() for line in f.readlines()]
    
    # Combine cations and anions
    print(f'Combining {len(finalized_cations)} cations and {len(finalized_anions)} anions')
    combined_ions = combine_ions(
        finalized_cations[:max_num_ions], 
        finalized_anions[:max_num_ions]
    )
    
    # Predict melting points
    print(f'Predicting melting points for {len(combined_ions)} ILs')
    with open(mp_model_path, 'rb') as f:
        mp_model = pickle.load(f)
    # combined_ion_emols = EMolContainer.from_smiles_list(combined_ions)
    # features = get_descriptors(combined_ion_emols, mp_model.desc_type)
    batch_size = 10000
    mp_predictions = []
    for i in tqdm(range(0, len(combined_ions), batch_size), desc='Predicting melting points'):
        ions = combined_ions[i:i+batch_size]
        emols = EMolContainer.from_smiles_list(ions)
        features = get_descriptors(emols, mp_model.desc_type)
        mp_predictions.extend(mp_model.predict(features))
    mp_predictions = np.array(mp_predictions)
    
    # Sort ILs by melting points
    sorted_indices = np.argsort(mp_predictions)
    sorted_ions = [combined_ions[i] for i in sorted_indices]
    
    # Select top N ILs
    top_ils = sorted_ions[:top_n]
    with open(OUTPUT_DIR / 'top_generated_ils.txt', 'w') as f:
        for ion in top_ils:
            f.write(ion + '\n')
    return sorted_ions


if __name__ == '__main__':
    cation_model_path = str(REPO_PATH / 'step2_cVAE' / 'cation_cVAE.pt')
    anion_model_path = str(REPO_PATH / 'step2_cVAE' / 'anion_cVAE.pt')
    cation_scorer_path = str(REPO_PATH / 'step1_ion_scorer' / 'output' / 'cation_scorer_rdkit2d.pkl')
    anion_scorer_path = str(REPO_PATH / 'step1_ion_scorer' / 'output' / 'anion_scorer_rdkit2d.pkl')
    mp_model_path = str(REPO_PATH / 'step3_melting_point_prediction' / 'output' / 'tabpfn_rdkit2d_model.pkl')
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--cation-vae-path', type=str, default=cation_model_path)
    parser.add_argument('--anion-vae-path', type=str, default=anion_model_path)
    parser.add_argument('--cation-scorer-path', type=str, default=cation_scorer_path)
    parser.add_argument('--anion-scorer-path', type=str, default=anion_scorer_path)
    parser.add_argument('--mp-model-path', type=str, default=mp_model_path)
    parser.add_argument('--num-ions', type=int, default=10000)
    parser.add_argument('--max-num-ions', type=int, default=1000)
    parser.add_argument('--top-n', type=int, default=5000)
    parser.add_argument('--force-sample', type=bool, default=False)
    args = parser.parse_args()   
    
    generate_ils(
        cation_pipe_path=args.cation_vae_path, 
        anion_pipe_path=args.anion_vae_path, 
        num_ions=args.num_ions, 
        max_num_ions=args.max_num_ions, 
        cation_scorer_path=args.cation_scorer_path, 
        anion_scorer_path=args.anion_scorer_path, 
        mp_model_path=args.mp_model_path, 
        force_sample=args.force_sample,
        top_n=args.top_n
    )
    