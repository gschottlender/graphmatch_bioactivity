"""Stable RDKit-to-PyG featurization used by published GraphMatch checkpoints."""
from __future__ import annotations

from typing import Iterable

import torch
from rdkit import Chem
from torch_geometric.data import Data


ATOM_TYPES = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53, 11, 12, 19, 20, 26, 30)
DEGREES = (0, 1, 2, 3, 4, 5)
FORMAL_CHARGES = (-2, -1, 0, 1, 2)
TOTAL_HS = (0, 1, 2, 3, 4)
HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
CHIRAL_TAGS = (
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
)
BOND_TYPES = (
    Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC,
)
BOND_STEREO = (
    Chem.rdchem.BondStereo.STEREONONE, Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE, Chem.rdchem.BondStereo.STEREOANY,
)


def _one_hot_other(value, choices):
    return [float(value == item) for item in choices] + [float(value not in choices)]


def atom_features(atom):
    values = _one_hot_other(atom.GetAtomicNum(), ATOM_TYPES)
    values += _one_hot_other(atom.GetTotalDegree(), DEGREES)
    values += _one_hot_other(atom.GetFormalCharge(), FORMAL_CHARGES)
    values += _one_hot_other(atom.GetTotalNumHs(), TOTAL_HS)
    values += _one_hot_other(atom.GetHybridization(), HYBRIDIZATIONS)
    values += _one_hot_other(atom.GetChiralTag(), CHIRAL_TAGS)
    return values + [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() / 100.0]


def bond_features(bond):
    values = _one_hot_other(bond.GetBondType(), BOND_TYPES)
    values += _one_hot_other(bond.GetStereo(), BOND_STEREO)
    return values + [float(bond.GetIsConjugated()), float(bond.GetIsAromatic()), float(bond.IsInRing())]


ATOM_FEATURE_DIM = sum(len(items) + 1 for items in (ATOM_TYPES, DEGREES, FORMAL_CHARGES, TOTAL_HS, HYBRIDIZATIONS, CHIRAL_TAGS)) + 3
BOND_FEATURE_DIM = len(BOND_TYPES) + 1 + len(BOND_STEREO) + 1 + 3


class MoleculeData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "rev_edge_index":
            return int(self.edge_index.size(1))
        return super().__inc__(key, value, *args, **kwargs)


def canonicalize_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("Invalid SMILES")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def smiles_to_graph(smiles: str) -> MoleculeData:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("Invalid SMILES")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    x = torch.tensor([atom_features(atom) for atom in molecule.GetAtoms()], dtype=torch.float32)
    edges, attributes, reverse = [], [], []
    for bond in molecule.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feature = bond_features(bond)
        index = len(edges)
        edges.extend([(left, right), (right, left)])
        attributes.extend([feature, feature])
        reverse.extend([index + 1, index])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(attributes, dtype=torch.float32)
        rev_edge_index = torch.tensor(reverse, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, BOND_FEATURE_DIM), dtype=torch.float32)
        rev_edge_index = torch.empty((0,), dtype=torch.long)
    return MoleculeData(x=x, edge_index=edge_index, edge_attr=edge_attr,
                        rev_edge_index=rev_edge_index, smiles=canonical)


def build_graph_store(smiles: Iterable[str]):
    return {value: smiles_to_graph(value) for value in sorted(set(map(str, smiles)))}

