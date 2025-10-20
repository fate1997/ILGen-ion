import argparse
import pathlib
import pickle
import pprint
import os
from typing import Dict, Literal, Tuple

import numpy as np
import seaborn as sns
import yaml
from matplotlib import pyplot as plt
from moima.utils.evaluator.classification import ClassificationMetrics
from molops.descriptors import get_descriptors
from molops.emol import EMolContainer
from scipy.special import expit, logit
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATABASE_DIR = pathlib.Path(__file__).resolve().parent.parent / 'database'
DEFAULT_IL_PATH = str(DATABASE_DIR / 'ionic_liquid' / 'il_{ion_type}s.csv')
DEFAULT_PUBCHEM_PATH= str(DATABASE_DIR / 'pubchem' / 'pubchem_{ion_type}s.csv')
OUTPUT_DIR = pathlib.Path(__file__).resolve().parent / 'output'

os.makedirs(OUTPUT_DIR, exist_ok=True)

class IonScorer:
    """Ion scorer to predict the score of an ion. A higher score means the ion
    is more likely to be an ionic liquid.
    """
    def __init__(
        self, 
        ion_type: Literal['cation', 'anion'] = 'cation',
        desc_type: Literal['ecfp', 'rdkit2d'] = 'rdkit2d'
    ):
        self.ion_type = ion_type
        self.desc_type = desc_type
        
        # Initialize the model
        self.scaler = StandardScaler()
        self.model = Lasso(alpha=0.018, random_state=42, max_iter=100000)
        self.feature_cols = None
        self.select_features_idx = None
    
    @classmethod
    def from_pickle(cls, path: str) -> 'IonScorer':
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def __call__(self, emols: EMolContainer, show_tqdm: bool=False) -> np.ndarray:
        descs = get_descriptors(emols, self.desc_type, show_tqdm=show_tqdm)
        if self.select_features_idx is not None:
            descs = descs[:, self.select_features_idx]
        descs = self.scaler.transform(descs)
        # For row with nan, set the score to
        nan_rows = np.isnan(descs).any(axis=1)
        descs[nan_rows] = 0
        pred_scores = self.model.predict(descs)
        scores = expit(pred_scores)
        scores[nan_rows] = np.nan
        return scores
        
    def to_pickle(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    def extract_Xy(
        self, 
        il_path: str = DEFAULT_IL_PATH, 
        pubchem_path: str = DEFAULT_PUBCHEM_PATH
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract the X and y from the IL and PubChem data.
        
        Args:
            il_path (str): The path to the IL data.
            pubchem_path (str): The path to the PubChem data.
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: The X and y.
        """
        # Load the molecules
        il_path = il_path.format(ion_type=self.ion_type)
        pubchem_path = pubchem_path.format(ion_type=self.ion_type)
        il_emols = EMolContainer.from_csv(il_path)
        pubchem_emols = EMolContainer.from_csv(pubchem_path, num_samples=len(il_emols))
        
        # Get the descriptors
        il_descs, cols = get_descriptors(il_emols, self.desc_type, return_columns=True)
        self.feature_cols = cols
        pubchem_descs = get_descriptors(pubchem_emols, self.desc_type)
        
        # Remove rows with nan #!TODO: check if this is the right way to handle nan
        il_nan = np.isnan(il_descs).any(axis=1)
        pubchem_nan = np.isnan(pubchem_descs).any(axis=1)
        il_descs = il_descs[~il_nan]
        pubchem_descs = pubchem_descs[~pubchem_nan]
        
        # Assign labels and combine the data
        il_labels = [1] * il_descs.shape[0]
        pubchem_labels = [0] * pubchem_descs.shape[0]
        X = np.vstack([il_descs, pubchem_descs])
        y = np.array(il_labels + pubchem_labels)
        return X, y
    
    def rank_features(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        nfold: int=5,
        write_output: bool=True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rank the features based on their importance.
        
        Args:
            X (np.ndarray): The X.
            y (np.ndarray): The y.
            nfold (int): The number of folds.
            write_output (bool): Whether to write the output.

        Returns:
            Tuple[np.ndarray, np.ndarray]: The feature names and the sorted indices.
        """
        print('Ranking features...')
        importances = []
        for i in range(nfold):
            self.train(X, y, random_state=i+100, log_and_write=False)
            importances.append(self.model.coef_)
        importances = np.array(importances)
        importances = np.abs(importances)
        mean_importances = np.mean(importances, axis=0)
        std_importances = np.std(importances, axis=0)
        sorted_idx = np.argsort(-mean_importances)
        feature_importance = mean_importances[sorted_idx]
        feature_names = np.array(self.feature_cols)[sorted_idx]
        if write_output:
            important_path = OUTPUT_DIR / f'{self.ion_type}_important_features_{self.desc_type}.txt'
            with open(important_path, 'w') as f:
                for i in range(feature_names.shape[0]):
                    f.write(f'{feature_names[i]}: {feature_importance[i]}\n')
        return feature_names, sorted_idx
    
    def workflow(
        self, 
        il_path: str = DEFAULT_IL_PATH,
        pubchem_path: str = DEFAULT_PUBCHEM_PATH,
        num_pubchem: int = 10000,
        top_n: int=25,
        label_smooth_alpha: float=0.2,
        write_output: bool=True,
    ):
        X, y = self.extract_Xy(il_path, pubchem_path)
        _, sorted_idx = self.rank_features(X, y, write_output=write_output)
        self.select_features_idx = sorted_idx[:top_n]
        metrics = self.train(X, y, label_smooth_alpha, select_features=sorted_idx[:top_n])
        if write_output:
            self.to_pickle(OUTPUT_DIR / f'{self.ion_type}_scorer_{self.desc_type}.pkl')
            img_path = OUTPUT_DIR / f'{self.ion_type}_score_distribution_{self.desc_type}.png'
            self.plot_distribution(il_path, pubchem_path, img_path, num_pubchem)
        return metrics        
        
    def train(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        label_smooth_alpha: float=0.2, 
        select_features: np.ndarray=None, 
        random_state: int=42,
        log_and_write: bool=True
    ) -> Dict[str, float]:
        if select_features is not None:
            X = X[:, select_features]        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )
        # Label smoothing
        y_train = y_train * (1 - label_smooth_alpha) + label_smooth_alpha / 2
        y_train = np.clip(y_train, 1e-8, 1 - 1e-8)
        y_train = logit(y_train)
        
        # Standardization
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = self.model.predict(X_test)
        y_pred = (expit(y_pred) > 0.5).astype(int)
        metrics = ClassificationMetrics(y_test, y_pred).get_metrics()
        if not log_and_write:
            return metrics

        with open(OUTPUT_DIR / f'{self.ion_type}_metrics_{self.desc_type}.yaml', 'w') as f:
            yaml.dump(metrics, f)
        pprint.pprint(metrics, indent=4, underscore_numbers=True)
        return metrics
    
    def plot_distribution(
        self, 
        il_path: str = DEFAULT_IL_PATH,
        pubchem_path: str = DEFAULT_PUBCHEM_PATH,
        img_path: str = None,
        num_pubchem: int = 10000
    ):
        """Plot the distribution of the scores.
        
        Args:
            il_path (str): The path to the IL data.
            pubchem_path (str): The path to the PubChem data.
            img_path (str): The path to save the image.
            num_pubchem (int): The number of PubChem samples.
        """
        il_path = il_path.format(ion_type=self.ion_type)
        pubchem_path = pubchem_path.format(ion_type=self.ion_type)
        
        il_emols = EMolContainer.from_csv(il_path)
        pubchem_emols = EMolContainer.from_csv(pubchem_path, num_samples=num_pubchem)
        
        il_scores = self(il_emols)
        pubchem_scores = self(pubchem_emols)
        # Set font
        plt.rcParams['font.family'] = 'Arial'
        plt.rcParams['font.size'] = 14
        plt.figure(figsize=(10, 6))
        plt.hist(il_scores, color='#4793AF', label='Collected', density=True, 
                     alpha=0.8, bins=20)
        plt.hist(pubchem_scores, color='#DD5746', label='PubChem', 
                     density=True, alpha=0.8, bins=20)
        plt.legend(loc='upper center')
        plt.xlabel('Predicted Scores')
        plt.ylabel('Probability Density')
        if img_path is not None:
            plt.savefig(img_path, dpi=600, bbox_inches='tight')
        

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ion-type', type=str, default='cation')
    parser.add_argument('--desc-type', type=str, default='rdkit2d')
    parser.add_argument('--write-output', type=int, default=1)
    parser.add_argument('--label-smooth-alpha', type=float, default=0.2)
    args = parser.parse_args()
    
    scorer = IonScorer(ion_type=args.ion_type, desc_type=args.desc_type)
    scorer.workflow(write_output=args.write_output, label_smooth_alpha=args.label_smooth_alpha)