import argparse
import os
import pathlib
import pickle
from typing import Literal, Union

import numpy as np
import pandas as pd
from molops.descriptors import get_descriptors
from molops.emol import EMolContainer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from tabpfn import TabPFNRegressor

DATABASE_DIR = pathlib.Path(__file__).parent.parent / 'database'
GENERAL_MP_PATH = DATABASE_DIR / 'melting_point' / 'melting_point_110k.csv'
IL_MP_PATH = DATABASE_DIR / 'melting_point' / 'IL_melting_point.csv'
OUTPUT_DIR = pathlib.Path(__file__).parent / 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def train(
    model_name: Literal['xgb', 'tabpfn'],
    mp_csv_path: str = GENERAL_MP_PATH,
    desc_type: Literal['ecfp', 'rdkit2d'] = 'ecfp',
    output_dir: str = OUTPUT_DIR
) -> Union[XGBRegressor, TabPFNRegressor]:
    """Train a model for melting point prediction.
    
    Args:
        model_name (Literal['xgb', 'tabpfn']): The name of the model to train.
        mp_csv_path (str): The path to the CSV file containing the melting point data.
        desc_type (Literal['ecfp', 'rdkit2d']): The type of descriptor to use.
        output_dir (str): The directory to save the model.
    
    Returns:
        Union[XGBRegressor, TabPFNRegressor]: The trained model.
    """
    df = pd.read_csv(mp_csv_path)
    smiles_list = df['smiles'].tolist()
    smiles_list_double = []
    for smiles in smiles_list:
        if '.' not in smiles:
            smiles = f'{smiles}.{smiles}'
        smiles_list_double.append(smiles)
    
    emols = EMolContainer.from_smiles_list(
        smiles_list_double, feature_dict={'mpK': df['mpK'].tolist()}
    )
    features = get_descriptors(emols, desc_type)
    # is_mixture = np.array(['.' in emol.smiles for emol in emols])
    # features = np.concatenate([features, is_mixture[:, None]], axis=1)
    labels = np.array(emols.features['mpK'])
    
    X_train, X_test, y_train, y_test = train_test_split(
        features, 
        labels, test_size=0.2, 
        random_state=42
    )
    
    if model_name == 'xgb':
        model = XGBRegressor(n_estimators=1000, random_state=42)
    elif model_name == 'tabpfn':
        # ! TabPFN is not able to handle a large number of examples
        model = TabPFNRegressor(ignore_pretraining_limits=True)
    else:
        raise ValueError(f'Invalid model name: {model_name}')
    
    print(f'Training {model_name} model using {desc_type} descriptors...')
    model.fit(X_train, y_train)
    model.desc_type = desc_type
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f'Test Set RMSE: {rmse:.4f}, R2: {r2:.4f}')
    pd.DataFrame({'y_pred': y_pred, 'y_true': y_test}).to_csv(
        pathlib.Path(output_dir) / f'{model_name}_{desc_type}_test_set.csv', 
        index=False
    )
    
    # Test on IL data
    emols_ils = EMolContainer.from_csv(IL_MP_PATH, property_cols=['mpK'])
    X_ils = get_descriptors(emols_ils, desc_type)
    y_ils = np.array(emols_ils.features['mpK'])
    y_pred_ils = model.predict(X_ils)
    rmse_ils = np.sqrt(mean_squared_error(y_ils, y_pred_ils))
    r2_ils = r2_score(y_ils, y_pred_ils)
    print(f'IL Set RMSE: {rmse_ils:.4f}, R2: {r2_ils:.4f}')
    pd.DataFrame({'y_pred': y_pred_ils, 'y_true': y_ils}).to_csv(
        pathlib.Path(output_dir) / f'{model_name}_{desc_type}_IL_test_set.csv', 
        index=False
    )
    
    output_path = pathlib.Path(output_dir) / f'{model_name}_{desc_type}_model.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(model, f)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-name', type=str, default='xgb', choices=['xgb', 'tabpfn'])
    parser.add_argument('--mp-path', type=str, default=str(GENERAL_MP_PATH))
    parser.add_argument('--desc-type', type=str, default='rdkit2d', choices=['ecfp', 'rdkit2d'])
    parser.add_argument('--output-dir', type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()
    train(args.model_name, args.mp_path, args.desc_type, args.output_dir)