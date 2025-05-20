import pathlib
import sys
from typing import List, Union
import argparse
import pandas as pd
from tqdm import tqdm

import numpy as np
from molops.emol import EMolContainer

sys.path.append(str(pathlib.Path(__file__).parent))
from ion_scorer import IonScorer, OUTPUT_DIR, DEFAULT_PUBCHEM_PATH


ION_SCORER_PATH = str(OUTPUT_DIR / '{ion_type}_scorer_rdkit2d.pkl')

def assign_ion_score(
    csv_path: str,
    ion_scorer_path: str,
    chunksize: int = 200000
):
    """Assign ion score to a list of smiles.
    
    Args:
        csv_path (str): The path to the csv file. The csv file should have a 
            column named 'smiles'.
        ion_scorer_path (str): The path to the ion scorer.
        chunksize (int): The number of rows to read at a time.
    """
    ion_scorer = IonScorer.from_pickle(ion_scorer_path)
    output_path = csv_path.replace('.csv', '_scores.csv')
    
    csv_iterator = pd.read_csv(csv_path, chunksize=chunksize)
    write_header = True
    for i, chunk in enumerate(csv_iterator):
        print(f'Processing chunk {i+1}...')
        smiles_list = chunk['smiles'].tolist()
        emols = EMolContainer.from_smiles_list(smiles_list)
        ion_scores = ion_scorer(emols, show_tqdm=True)
        chunk['score'] = ion_scores
        chunk['y'] = (ion_scores > 0.5).astype(int)
        chunk.to_csv(output_path, index=False, mode='a', header=write_header)
        write_header = False


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ion-type', type=str, default='cation')
    parser.add_argument('--chunksize', type=int, default=200000)
    args = parser.parse_args()
    
    ion_scorer_path = ION_SCORER_PATH.format(ion_type=args.ion_type)
    csv_path = str(DEFAULT_PUBCHEM_PATH.format(ion_type=args.ion_type))
    assign_ion_score(csv_path, ion_scorer_path, args.chunksize)