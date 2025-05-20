import pickle
import pathlib

import cirpy
from ionic_liquid import IonicLiquid
from molbloom import buy
from typing import List, Tuple
from molops.descriptors import get_descriptors
from molops.emol import EMolContainer
from rdkit import Chem

REPO_DIR = pathlib.Path(__file__).parent.parent
DEFAULT_MP_MODEL_PATH = (
    REPO_DIR / 'step3_melting_point_prediction' / 'output' / 'xgb_rdkit2d_model.pkl'
)


class SynthesisFilter:
    def __init__(self):
        il_empty = IonicLiquid(None, None)
        self.cation_precursor_fn = il_empty.get_cation_precursors
        self.anion_precursor_fn = il_empty.get_anion_precursors
    
    def filter_cation(self, cation: Chem.Mol) -> bool:
        cation_precursors = self.cation_precursor_fn(cation)
        if len(cation_precursors) == 0:
            return False
        
        successed_cation_precursors = []
        for precursor in cation_precursors:
            if self.all_cas_exists(*precursor) or \
                self.all_cmpd_purchasable(*precursor):
                successed_cation_precursors.append(precursor)
        if len(successed_cation_precursors) == 0:
            return False
        
        return True
    
    def filter_anion(self, anion: Chem.Mol) -> bool:
        anion_precursors = self.anion_precursor_fn(anion)
        if len(anion_precursors) == 0:
            return False
        
        successed_anion_precursors = []
        for precursor in anion_precursors:
            if self.all_cas_exists(precursor) or \
                self.all_cmpd_purchasable(precursor):
                successed_anion_precursors.append(precursor)
        if len(successed_anion_precursors) == 0:
            return False
        
        return True
    
    def get_precursors(self, il_smiles: str) -> Tuple[List[str], List[str]]:
        
        il = IonicLiquid.from_smiles(il_smiles)
        
        cation_precursors = il.cation_precursors
        anion_precursors = il.anion_precursors
        if len(cation_precursors) == 0 or len(anion_precursors) == 0:
            return None
        
        successed_cation_precursors = []
        successed_anion_precursors = []
        for precursor in cation_precursors:
            if self.all_cas_exists(*precursor) or \
                self.all_cmpd_purchasable(*precursor):
                successed_cation_precursors.append(precursor)
        for precursor in anion_precursors:
            if self.all_cas_exists(precursor) or \
                self.all_cmpd_purchasable(precursor):
                successed_anion_precursors.append(precursor)
        
        if len(successed_cation_precursors) == 0 or \
            len(successed_anion_precursors) == 0:
            return None
        return {
            'cation_precursors': successed_cation_precursors,
            'anion_precursors': successed_anion_precursors
        }
    
    @staticmethod
    def all_cas_exists(*smiles: str) -> bool:
        all_exists = True
        for s in smiles:
            try:
                cas = cirpy.resolve(s, 'cas')
            except Exception as e:
                cas = None
            if cas is None:
                all_exists = False
                break
        return all_exists
    
    @staticmethod
    def all_cmpd_purchasable(*smiles: str) -> bool:
        all_purchasable = True
        for s in smiles:
            if not buy(s, 'zinc20', True):
                all_purchasable = False
                break
        return all_purchasable
