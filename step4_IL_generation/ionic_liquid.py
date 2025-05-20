from dataclasses import dataclass
from typing import List, Literal, Tuple

from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.MolStandardize import rdMolStandardize

ANION_PAIRS = ['H', 'Li', 'K', 'Ag', 'Na']
CATION_PAIRS = ['Cl', 'Br', 'H', 'OH']
CATION_CHARGE_ATOMS = ['N', 'S', 'P']


@dataclass
class IonicLiquid:
    cation: str
    anion: str
    
    def __post_init__(self):
        if self.cation is not None and self.anion is not None:
            cation_mol = Chem.MolFromSmiles(self.cation)
            anion_mol = Chem.MolFromSmiles(self.anion)
            if cation_mol is None or anion_mol is None:
                raise ValueError('Invalid ion SMILES')
            self.cation_mol = Chem.AddHs(cation_mol)
            self.anion_mol = Chem.AddHs(anion_mol)
    
    @classmethod
    def from_smiles(cls, smiles: str) -> 'IonicLiquid':
        """Create an IonicLiquid from a SMILES string."""
        if '.' not in smiles:
            raise ValueError('Invalid ionic liquid SMILES')
        ion1, ion2 = smiles.split('.')
        ion1_charge = Chem.GetFormalCharge(Chem.MolFromSmiles(ion1))
        ion2_charge = Chem.GetFormalCharge(Chem.MolFromSmiles(ion2))
        if ion1_charge > 0 and ion2_charge < 0:
            return cls(ion1, ion2)
        elif ion1_charge < 0 and ion2_charge > 0:
            return cls(ion2, ion1)
        else:
            print('The charges of the ions are not opposite')
            return None
    
    @staticmethod
    def find_charge_atom(ion: Chem.Mol) -> Chem.Atom:
        """Find the charge atom in an ion."""
        charge_atoms = []
        for atom in ion.GetAtoms():
            if atom.GetFormalCharge() != 0:
                charge_atoms.append(atom)
        if len(charge_atoms) == 0:
            return None
        elif len(charge_atoms) == 1:
            return charge_atoms[0]
        else:
            print('Warning: multiple charged atoms found')
            return None

    @staticmethod
    def get_smiles(rdmol: Chem.Mol) -> str:
        """Get the SMILES string of an ion."""
        rdmol = Chem.RemoveHs(rdmol)
        # remove atom mapping
        for atom in rdmol.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(rdmol)
   
    @property
    def anion_precursors(self) -> List[str]:
        """Get the precursors of the anion."""
        return self.get_anion_precursors(self.anion_mol)
    
    def get_anion_precursors(self, anion_mol: Chem.Mol) -> List[str]:
        """Get the precursors of the anion."""
        uncharger = rdMolStandardize.Uncharger()
        uncharge_anion = uncharger.uncharge(anion_mol)
        uncharge_anions = []
        if self.find_charge_atom(uncharge_anion) is None:
            smiles = self.get_smiles(uncharge_anion)
            uncharge_anions.append(smiles)
        anion_salts = [f'[{pair}+].{self.get_smiles(anion_mol)}' for pair in ANION_PAIRS]
        uncharge_anions += [Chem.CanonSmiles(anion_salt) for anion_salt in anion_salts]
        return uncharge_anions
    
    @property
    def cation_precursors(self) -> List[str]:
        """Get the precursors of the cation."""
        return self.get_cation_precursors(self.cation_mol)
        
    def get_cation_precursors(self, cation_mol: Chem.Mol) -> List[str]:
        """Get the precursors of the cation."""
        charge_atom = self.find_charge_atom(cation_mol)
        if charge_atom is None or isinstance(charge_atom, list):
            print('Cation with 0 or multiple charge atoms is not supported')
            return []
        if charge_atom.GetSymbol() not in CATION_CHARGE_ATOMS:
            print('Cation with charge atom not in N, S, P is not supported')
            return []
        
        possible_broken_bonds = []
        neighbors = charge_atom.GetNeighbors()
        if charge_atom.IsInRing():
            for neighbor in neighbors:
                src, dst = charge_atom.GetIdx(), neighbor.GetIdx()
                bond = cation_mol.GetBondBetweenAtoms(src, dst)
                if bond.GetBondType() != Chem.BondType.SINGLE:
                    continue
                if neighbor.IsInRing():
                    continue
                possible_broken_bonds.append((src, dst))
        else:
            for neighbor in neighbors:
                src, dst = charge_atom.GetIdx(), neighbor.GetIdx()
                bond = cation_mol.GetBondBetweenAtoms(src, dst)
                if bond.GetBondType() != Chem.BondType.SINGLE:
                    continue
                possible_broken_bonds.append((src, dst))
        precursors = []
        for src, dst in possible_broken_bonds:
            for pair in CATION_PAIRS:
                comp = self.break_cation(cation_mol, src, dst, pair)
                precursors.append(comp)
        return precursors
    
    def show_cation_precursors(self, figsize: tuple = (300, 300)) -> Image.Image:
        rdmols = []
        for comp1, comp2 in self.cation_precursors:
            rdmols.append(Chem.MolFromSmiles(comp1))
            rdmols.append(Chem.MolFromSmiles(comp2))
        return Draw.MolsToGridImage(rdmols, molsPerRow=2, subImgSize=figsize)
    
    def break_cation(
        self,
        cation: Chem.Mol, 
        charge_atom: int, 
        neighbor: int,
        cation_pair: str
    ) -> Tuple[str, str]:
        cation_rwmol = Chem.RWMol(cation)
        cation_rwmol.RemoveBond(charge_atom, neighbor)
        cation_rwmol.GetAtomWithIdx(charge_atom).SetFormalCharge(0)
        if cation_pair == 'OH':
            oxygen = cation_rwmol.AddAtom(Chem.Atom('O'))
            cation_rwmol.AddBond(neighbor, oxygen, Chem.BondType.SINGLE)
            hydrogen = cation_rwmol.AddAtom(Chem.Atom('H'))
            cation_rwmol.AddBond(oxygen, hydrogen, Chem.BondType.SINGLE)
        else:
            atom_idx = cation_rwmol.AddAtom(Chem.Atom(cation_pair))
            cation_rwmol.AddBond(neighbor, atom_idx, Chem.BondType.SINGLE)
        rdmol = cation_rwmol.GetMol()
        components = Chem.GetMolFrags(rdmol, asMols=True)
        return (self.get_smiles(components[0]), self.get_smiles(components[1]))
            
    
    def view(
        self, 
        obj: Literal['cation', 'anion', 'all'],
        show_index: bool = False,
        hide_hydrogens: bool = False,
        figsize: tuple = (300, 300)
    ) -> Image.Image:
        if obj == 'cation':
            mol = self.cation_mol
        elif obj == 'anion':
            mol = self.anion_mol
        elif obj == 'all':
            mol = Chem.CombineMols(self.cation_mol, self.anion_mol)
        
        if show_index:
            for atom in mol.GetAtoms():
                atom.SetProp('molAtomMapNumber', str(atom.GetIdx()))
        if hide_hydrogens:
            mol = Chem.RemoveHs(mol)
        return Draw.MolToImage(mol, size=figsize)