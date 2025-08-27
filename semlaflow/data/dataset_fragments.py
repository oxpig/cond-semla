import os
import numpy as np
import pandas as pd
import pickle
import torch

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from semlaflow.data import const


from pdb import set_trace

from rdkit import Chem, Geometry
from semlaflow.preprocess import *

def create_conformer(coords):
    conformer = Chem.Conformer()
    for i, (x, y, z) in enumerate(coords):
        conformer.SetAtomPosition(i, Geometry.Point3D(x, y, z))
    return conformer


def build_molecules(one_hot, x, node_mask, is_geom, margins=const.MARGINS_EDM):
    molecules = []
    for i in range(len(one_hot)):
        mask = node_mask[i].squeeze() == 1
        atom_types = one_hot[i][mask].argmax(dim=1).detach().cpu()
        positions = x[i][mask].detach().cpu()
        mol = build_molecule(positions, atom_types, is_geom, margins=margins)
        molecules.append(mol)

    return molecules


def build_molecule(positions, atom_types, is_geom, margins=const.MARGINS_EDM):
    idx2atom = const.GEOM_IDX2ATOM if is_geom else const.IDX2ATOM
    X, A, E = build_xae_molecule(positions, atom_types, is_geom=is_geom, margins=margins)
    mol = Chem.RWMol()
    for atom in X:
        a = Chem.Atom(idx2atom[atom.item()])
        mol.AddAtom(a)

    all_bonds = torch.nonzero(A)
    for bond in all_bonds:
        mol.AddBond(bond[0].item(), bond[1].item(), const.BOND_DICT[E[bond[0], bond[1]].item()])

    mol.AddConformer(create_conformer(positions.detach().cpu().numpy().astype(np.float64)))
    return mol


def build_xae_molecule(positions, atom_types, is_geom, margins=const.MARGINS_EDM):
    """ Returns a triplet (X, A, E): atom_types, adjacency matrix, edge_types
        args:
        positions: N x 3  (already masked to keep final number nodes)
        atom_types: N
        returns:
        X: N         (int)
        A: N x N     (bool) (binary adjacency matrix)
        E: N x N     (int)  (bond type, 0 if no bond) such that A = E.bool()
    """
    n = positions.shape[0]
    X = atom_types
    A = torch.zeros((n, n), dtype=torch.bool)
    E = torch.zeros((n, n), dtype=torch.int)

    idx2atom = const.GEOM_IDX2ATOM if is_geom else const.IDX2ATOM

    pos = positions.unsqueeze(0)
    dists = torch.cdist(pos, pos, p=2).squeeze(0)
    for i in range(n):
        for j in range(i):

            pair = sorted([atom_types[i], atom_types[j]])
            order = get_bond_order(idx2atom[pair[0].item()], idx2atom[pair[1].item()], dists[i, j], margins=margins)

            # TODO: a batched version of get_bond_order to avoid the for loop
            if order > 0:
                # Warning: the graph should be DIRECTED
                A[i, j] = 1
                E[i, j] = order

    return X, A, E


def get_bond_order(atom1, atom2, distance, check_exists=True, margins=const.MARGINS_EDM):
    distance = 100 * distance  # We change the metric

    # Check exists for large molecules where some atom pairs do not have a
    # typical bond length.
    if check_exists:
        if atom1 not in const.BONDS_1:
            return 0
        if atom2 not in const.BONDS_1[atom1]:
            return 0

    # margin1, margin2 and margin3 have been tuned to maximize the stability of the QM9 true samples
    if distance < const.BONDS_1[atom1][atom2] + margins[0]:

        # Check if atoms in bonds2 dictionary.
        if atom1 in const.BONDS_2 and atom2 in const.BONDS_2[atom1]:
            thr_bond2 = const.BONDS_2[atom1][atom2] + margins[1]
            if distance < thr_bond2:
                if atom1 in const.BONDS_3 and atom2 in const.BONDS_3[atom1]:
                    thr_bond3 = const.BONDS_3[atom1][atom2] + margins[2]
                    if distance < thr_bond3:
                        return 3  # Triple
                return 2  # Double
        return 1  # Single
    return 0  # No bond
def read_sdf(sdf_path):
    with Chem.SDMolSupplier(sdf_path, sanitize=False) as supplier:
        for molecule in supplier:
            yield molecule


def get_one_hot(atom, atoms_dict):
    one_hot = np.zeros(len(atoms_dict))
    one_hot[atoms_dict[atom]] = 1
    return one_hot


def parse_molecule(mol, is_geom):
    one_hot = []
    charges = []
    atom2idx = const.GEOM_ATOM2IDX if is_geom else const.ATOM2IDX
    charges_dict = const.GEOM_CHARGES if is_geom else const.CHARGES
    for atom in mol.GetAtoms():
        one_hot.append(get_one_hot(atom.GetSymbol(), atom2idx))
        charges.append(charges_dict[atom.GetSymbol()])
    positions = mol.GetConformer().GetPositions()
    return positions, np.array(one_hot), np.array(charges)


class ZincDataset(Dataset):
    def __init__(self, data_path, prefix, device):
        dataset_path = os.path.join(data_path, f'{prefix}.pt')
        if os.path.exists(dataset_path):
            self.data = torch.load(dataset_path, map_location=device)
        else:
            print(f'Preprocessing dataset with prefix {prefix}')
            self.data = ZincDataset.preprocess(data_path, prefix, device)
            torch.save(self.data, dataset_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]

    @staticmethod
    def preprocess(data_path, prefix, device):
        data = []
        table_path = os.path.join(data_path, f'{prefix}_table.csv')
        fragments_path = os.path.join(data_path, f'{prefix}_frag.sdf')
        linkers_path = os.path.join(data_path, f'{prefix}_link.sdf')

        is_geom = ('geom' in prefix) or ('MOAD' in prefix)
        is_multifrag = 'multifrag' in prefix

        table = pd.read_csv(table_path)
        generator = tqdm(zip(table.iterrows(), read_sdf(fragments_path), read_sdf(linkers_path)), total=len(table))
        for (_, row), fragments, linker in generator:
            uuid = row['uuid']
            name = row['molecule']
            frag_pos, frag_one_hot, frag_charges = parse_molecule(fragments, is_geom=is_geom)
            link_pos, link_one_hot, link_charges = parse_molecule(linker, is_geom=is_geom)

            positions = np.concatenate([frag_pos, link_pos], axis=0)
            one_hot = np.concatenate([frag_one_hot, link_one_hot], axis=0)
            charges = np.concatenate([frag_charges, link_charges], axis=0)
            anchors = np.zeros_like(charges)

            if is_multifrag:
                for anchor_idx in map(int, row['anchors'].split('-')):
                    anchors[anchor_idx] = 1
            else:
                anchors[row['anchor_1']] = 1
                anchors[row['anchor_2']] = 1
            fragment_mask = np.concatenate([np.ones_like(frag_charges), np.zeros_like(link_charges)])
            linker_mask = np.concatenate([np.zeros_like(frag_charges), np.ones_like(link_charges)])

            data.append({
                'uuid': uuid,
                'name': name,
                'positions': torch.tensor(positions, dtype=const.TORCH_FLOAT, device=device),
                'one_hot': torch.tensor(one_hot, dtype=const.TORCH_FLOAT, device=device),
                'charges': torch.tensor(charges, dtype=const.TORCH_FLOAT, device=device),
                'anchors': torch.tensor(anchors, dtype=const.TORCH_FLOAT, device=device),
                'fragment_mask': torch.tensor(fragment_mask, dtype=const.TORCH_FLOAT, device=device),
                'linker_mask': torch.tensor(linker_mask, dtype=const.TORCH_FLOAT, device=device),
                'num_atoms': len(positions),
            })

        return data


class MOADDataset(Dataset):
    def __init__(self, data=None, data_path=None, prefix=None, device=None):
        assert (data is not None) or all(x is not None for x in (data_path, prefix, device))
        if data is not None:
            self.data = data
            return

        if '.' in prefix:
            prefix, pocket_mode = prefix.split('.')
        else:
            parts = prefix.split('_')
            prefix = '_'.join(parts[:-1])
            pocket_mode = parts[-1]

        dataset_path = os.path.join(data_path, f'{prefix}_{pocket_mode}.pt')
        if os.path.exists(dataset_path):
            self.data = torch.load(dataset_path, map_location=device)
        else:
            print(f'Preprocessing dataset with prefix {prefix}')
            self.data = self.preprocess(data_path, prefix, pocket_mode, device)
            torch.save(self.data, dataset_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]

    @staticmethod
    def preprocess(data_path, prefix, pocket_mode, device):
        data = []
        table_path = os.path.join(data_path, f'{prefix}_table.csv')
        fragments_path = os.path.join(data_path, f'{prefix}_frag.sdf')
        linkers_path = os.path.join(data_path, f'{prefix}_link.sdf')
        pockets_path = os.path.join(data_path, f'{prefix}_pockets.pkl')

        is_geom = True
        is_multifrag = 'multifrag' in prefix

        with open(pockets_path, 'rb') as f:
            pockets = pickle.load(f)

        table = pd.read_csv(table_path)
        generator = tqdm(
            zip(table.iterrows(), read_sdf(fragments_path), read_sdf(linkers_path), pockets),
            total=len(table)
        )
        for (_, row), fragments, linker, pocket_data in generator:
            pdb = row['molecule_name'].split('_')[0]
            if pdb in {
                '5ou2', '5ou3', '6hay',
                '5mo8', '5mo5', '5mo7', '5ctp', '5cu2', '5cu4', '5mmr', '5mmf',
                '5moe', '3iw7', '4i9n', '3fi2', '3fi3',
            }:
                print(f'Skipping pdb={pdb}')
                continue

            uuid = row['uuid']
            name = row['molecule']
            frag_pos, frag_one_hot, frag_charges = parse_molecule(fragments, is_geom=is_geom)
            link_pos, link_one_hot, link_charges = parse_molecule(linker, is_geom=is_geom)

            # Parsing pocket data
            pocket_pos = pocket_data[f'{pocket_mode}_coord']
            pocket_one_hot = []
            pocket_charges = []
            for atom_type in pocket_data[f'{pocket_mode}_types']:
                pocket_one_hot.append(get_one_hot(atom_type, const.GEOM_ATOM2IDX))
                pocket_charges.append(const.GEOM_CHARGES[atom_type])
            pocket_one_hot = np.array(pocket_one_hot)
            pocket_charges = np.array(pocket_charges)

            positions = np.concatenate([frag_pos, pocket_pos, link_pos], axis=0)
            one_hot = np.concatenate([frag_one_hot, pocket_one_hot, link_one_hot], axis=0)
            charges = np.concatenate([frag_charges, pocket_charges, link_charges], axis=0)
            anchors = np.zeros_like(charges)

            if is_multifrag:
                for anchor_idx in map(int, row['anchors'].split('-')):
                    anchors[anchor_idx] = 1
            else:
                anchors[row['anchor_1']] = 1
                anchors[row['anchor_2']] = 1

            fragment_only_mask = np.concatenate([
                np.ones_like(frag_charges),
                np.zeros_like(pocket_charges),
                np.zeros_like(link_charges)
            ])
            pocket_mask = np.concatenate([
                np.zeros_like(frag_charges),
                np.ones_like(pocket_charges),
                np.zeros_like(link_charges)
            ])
            linker_mask = np.concatenate([
                np.zeros_like(frag_charges),
                np.zeros_like(pocket_charges),
                np.ones_like(link_charges)
            ])
            fragment_mask = np.concatenate([
                np.ones_like(frag_charges),
                np.ones_like(pocket_charges),
                np.zeros_like(link_charges)
            ])

            data.append({
                'uuid': uuid,
                'name': name,
                'positions': torch.tensor(positions, dtype=const.TORCH_FLOAT, device=device),
                'one_hot': torch.tensor(one_hot, dtype=const.TORCH_FLOAT, device=device),
                'charges': torch.tensor(charges, dtype=const.TORCH_FLOAT, device=device),
                'anchors': torch.tensor(anchors, dtype=const.TORCH_FLOAT, device=device),
                'fragment_only_mask': torch.tensor(fragment_only_mask, dtype=const.TORCH_FLOAT, device=device),
                'pocket_mask': torch.tensor(pocket_mask, dtype=const.TORCH_FLOAT, device=device),
                'fragment_mask': torch.tensor(fragment_mask, dtype=const.TORCH_FLOAT, device=device),
                'linker_mask': torch.tensor(linker_mask, dtype=const.TORCH_FLOAT, device=device),
                'num_atoms': len(positions),
            })

        return data


class OptimisedMOADDataset(MOADDataset):
    # TODO: finish testing

    def __len__(self):
        return len(self.data['fragmentation_level_data'])

    def __getitem__(self, item):
        fragmentation_level_data = self.data['fragmentation_level_data'][item]
        protein_level_data = self.data['protein_level_data'][fragmentation_level_data['name']]
        return {
            **fragmentation_level_data,
            **protein_level_data,
        }

    @staticmethod
    def preprocess(data_path, prefix, pocket_mode, device):
        print('Preprocessing optimised version of the dataset')
        protein_level_data = {}
        fragmentation_level_data = []

        table_path = os.path.join(data_path, f'{prefix}_table.csv')
        fragments_path = os.path.join(data_path, f'{prefix}_frag.sdf')
        linkers_path = os.path.join(data_path, f'{prefix}_link.sdf')
        pockets_path = os.path.join(data_path, f'{prefix}_pockets.pkl')

        is_geom = True
        is_multifrag = 'multifrag' in prefix

        with open(pockets_path, 'rb') as f:
            pockets = pickle.load(f)

        table = pd.read_csv(table_path)
        generator = tqdm(
            zip(table.iterrows(), read_sdf(fragments_path), read_sdf(linkers_path), pockets),
            total=len(table)
        )
        for (_, row), fragments, linker, pocket_data in generator:
            uuid = row['uuid']
            name = row['molecule']
            frag_pos, frag_one_hot, frag_charges = parse_molecule(fragments, is_geom=is_geom)
            link_pos, link_one_hot, link_charges = parse_molecule(linker, is_geom=is_geom)

            # Parsing pocket data
            pocket_pos = pocket_data[f'{pocket_mode}_coord']
            pocket_one_hot = []
            pocket_charges = []
            for atom_type in pocket_data[f'{pocket_mode}_types']:
                pocket_one_hot.append(get_one_hot(atom_type, const.GEOM_ATOM2IDX))
                pocket_charges.append(const.GEOM_CHARGES[atom_type])
            pocket_one_hot = np.array(pocket_one_hot)
            pocket_charges = np.array(pocket_charges)

            positions = np.concatenate([frag_pos, pocket_pos, link_pos], axis=0)
            one_hot = np.concatenate([frag_one_hot, pocket_one_hot, link_one_hot], axis=0)
            charges = np.concatenate([frag_charges, pocket_charges, link_charges], axis=0)
            anchors = np.zeros_like(charges)

            if is_multifrag:
                for anchor_idx in map(int, row['anchors'].split('-')):
                    anchors[anchor_idx] = 1
            else:
                anchors[row['anchor_1']] = 1
                anchors[row['anchor_2']] = 1

            fragment_only_mask = np.concatenate([
                np.ones_like(frag_charges),
                np.zeros_like(pocket_charges),
                np.zeros_like(link_charges)
            ])
            pocket_mask = np.concatenate([
                np.zeros_like(frag_charges),
                np.ones_like(pocket_charges),
                np.zeros_like(link_charges)
            ])
            linker_mask = np.concatenate([
                np.zeros_like(frag_charges),
                np.zeros_like(pocket_charges),
                np.ones_like(link_charges)
            ])
            fragment_mask = np.concatenate([
                np.ones_like(frag_charges),
                np.ones_like(pocket_charges),
                np.zeros_like(link_charges)
            ])

            fragmentation_level_data.append({
                'uuid': uuid,
                'name': name,
                'anchors': torch.tensor(anchors, dtype=const.TORCH_FLOAT, device=device),
                'fragment_only_mask': torch.tensor(fragment_only_mask, dtype=const.TORCH_FLOAT, device=device),
                'pocket_mask': torch.tensor(pocket_mask, dtype=const.TORCH_FLOAT, device=device),
                'fragment_mask': torch.tensor(fragment_mask, dtype=const.TORCH_FLOAT, device=device),
                'linker_mask': torch.tensor(linker_mask, dtype=const.TORCH_FLOAT, device=device),
            })
            protein_level_data[name] = {
                'positions': torch.tensor(positions, dtype=const.TORCH_FLOAT, device=device),
                'one_hot': torch.tensor(one_hot, dtype=const.TORCH_FLOAT, device=device),
                'charges': torch.tensor(charges, dtype=const.TORCH_FLOAT, device=device),
                'num_atoms': len(positions),
            }

        return {
            'fragmentation_level_data': fragmentation_level_data,
            'protein_level_data': protein_level_data,
        }


def collate(batch):
    out = {}

    # Filter out big molecules
    # if 'pocket_mask' not in batch[0].keys():
    #    batch = [data for data in batch if data['num_atoms'] <= 50]
    # else:
    #    batch = [data for data in batch if data['num_atoms'] <= 1000]

    for i, data in enumerate(batch):
        for key, value in data.items():
            out.setdefault(key, []).append(value)

    for key, value in out.items():
        if key in const.DATA_LIST_ATTRS:
            continue
        if key in const.DATA_ATTRS_TO_PAD:
            out[key] = torch.nn.utils.rnn.pad_sequence(value, batch_first=True, padding_value=0)
            continue
        raise Exception(f'Unknown batch key: {key}')

    atom_mask = (out['fragment_mask'].bool() | out['linker_mask'].bool()).to(const.TORCH_INT)
    out['atom_mask'] = atom_mask[:, :, None]

    batch_size, n_nodes = atom_mask.size()

    # In case of MOAD edge_mask is batch_idx
    if 'pocket_mask' in batch[0].keys():
        batch_mask = torch.cat([
            torch.ones(n_nodes, dtype=const.TORCH_INT) * i
            for i in range(batch_size)
        ]).to(atom_mask.device)
        out['edge_mask'] = batch_mask
    else:
        edge_mask = atom_mask[:, None, :] * atom_mask[:, :, None]
        diag_mask = ~torch.eye(edge_mask.size(1), dtype=const.TORCH_INT, device=atom_mask.device).unsqueeze(0)
        edge_mask *= diag_mask
        out['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)

    for key in const.DATA_ATTRS_TO_ADD_LAST_DIM:
        if key in out.keys():
            out[key] = out[key][:, :, None]

    return out


def collate_with_fragment_edges(batch):
    out = {}

    # Filter out big molecules
    # batch = [data for data in batch if data['num_atoms'] <= 50]

    for i, data in enumerate(batch):
        for key, value in data.items():
            out.setdefault(key, []).append(value)

    for key, value in out.items():
        if key in const.DATA_LIST_ATTRS:
            continue
        if key in const.DATA_ATTRS_TO_PAD:
            out[key] = torch.nn.utils.rnn.pad_sequence(value, batch_first=True, padding_value=0)
            continue
        raise Exception(f'Unknown batch key: {key}')

    frag_mask = out['fragment_mask']
    edge_mask = frag_mask[:, None, :] * frag_mask[:, :, None]
    diag_mask = ~torch.eye(edge_mask.size(1), dtype=const.TORCH_INT, device=frag_mask.device).unsqueeze(0)
    edge_mask *= diag_mask

    batch_size, n_nodes = frag_mask.size()
    out['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)

    # Building edges and covalent bond values
    rows, cols, bonds = [], [], []
    for batch_idx in range(batch_size):
        for i in range(n_nodes):
            for j in range(n_nodes):
                rows.append(i + batch_idx * n_nodes)
                cols.append(j + batch_idx * n_nodes)

    edges = [torch.LongTensor(rows).to(frag_mask.device), torch.LongTensor(cols).to(frag_mask.device)]
    out['edges'] = edges

    atom_mask = (out['fragment_mask'].bool() | out['linker_mask'].bool()).to(const.TORCH_INT)
    out['atom_mask'] = atom_mask[:, :, None]

    for key in const.DATA_ATTRS_TO_ADD_LAST_DIM:
        if key in out.keys():
            out[key] = out[key][:, :, None]

    return out


def collate_with_fragment_without_pocket_edges(batch):
    out = {}

    # Filter out big molecules
    # batch = [data for data in batch if data['num_atoms'] <= 50]

    for i, data in enumerate(batch):
        for key, value in data.items():
            out.setdefault(key, []).append(value)

    for key, value in out.items():
        if key in const.DATA_LIST_ATTRS:
            continue
        if key in const.DATA_ATTRS_TO_PAD:
            out[key] = torch.nn.utils.rnn.pad_sequence(value, batch_first=True, padding_value=0)
            continue
        raise Exception(f'Unknown batch key: {key}')

    frag_mask = out['fragment_only_mask']
    edge_mask = frag_mask[:, None, :] * frag_mask[:, :, None]
    diag_mask = ~torch.eye(edge_mask.size(1), dtype=const.TORCH_INT, device=frag_mask.device).unsqueeze(0)
    edge_mask *= diag_mask

    batch_size, n_nodes = frag_mask.size()
    out['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)

    # Building edges and covalent bond values
    rows, cols, bonds = [], [], []
    for batch_idx in range(batch_size):
        for i in range(n_nodes):
            for j in range(n_nodes):
                rows.append(i + batch_idx * n_nodes)
                cols.append(j + batch_idx * n_nodes)

    edges = [torch.LongTensor(rows).to(frag_mask.device), torch.LongTensor(cols).to(frag_mask.device)]
    out['edges'] = edges

    atom_mask = (out['fragment_mask'].bool() | out['linker_mask'].bool()).to(const.TORCH_INT)
    out['atom_mask'] = atom_mask[:, :, None]

    for key in const.DATA_ATTRS_TO_ADD_LAST_DIM:
        if key in out.keys():
            out[key] = out[key][:, :, None]

    return out


def get_dataloader(dataset, batch_size, collate_fn=collate, shuffle=False):
    return DataLoader(dataset, batch_size, collate_fn=collate_fn, shuffle=shuffle)


def create_template(tensor, fragment_size, linker_size, fill=0):
    values_to_keep = tensor[:fragment_size]
    values_to_add = torch.ones(linker_size, tensor.shape[1], dtype=values_to_keep.dtype, device=values_to_keep.device)
    values_to_add = values_to_add * fill
    return torch.cat([values_to_keep, values_to_add], dim=0)


def create_templates_for_linker_generation(data, linker_sizes):
    """
    Takes data batch and new linker size and returns data batch where fragment-related data is the same
    but linker-related data is replaced with zero templates with new linker sizes
    """
    decoupled_data = []
    for i, linker_size in enumerate(linker_sizes):
        data_dict = {}
        fragment_mask = data['fragment_mask'][i].squeeze()
        fragment_size = fragment_mask.sum().int()
        for k, v in data.items():
            if k == 'num_atoms':
                # Computing new number of atoms (fragment_size + linker_size)
                data_dict[k] = fragment_size + linker_size
                continue
            if k in const.DATA_LIST_ATTRS:
                # These attributes are written without modification
                data_dict[k] = v[i]
                continue
            if k in const.DATA_ATTRS_TO_PAD:
                # Should write fragment-related data + (zeros x linker_size)
                fill_value = 1 if k == 'linker_mask' else 0
                template = create_template(v[i], fragment_size, linker_size, fill=fill_value)
                if k in const.DATA_ATTRS_TO_ADD_LAST_DIM:
                    template = template.squeeze(-1)
                data_dict[k] = template

        decoupled_data.append(data_dict)

    return collate(decoupled_data)

def create_dummy_molecule(coords):
    # Create an RDKit molecule object
    mol = Chem.RWMol()
    # Add dummy atoms to the molecule using the provided coordinates
    for coord in coords:
        x, y, z = coord
        atom = Chem.Atom(0)  # 0 represents a dummy atom
        atom.SetNoImplicit(True)  # Set to avoid implicit valence errors
        atom_idx = mol.AddAtom(atom)  # Add the atom to the molecule
    conf = Chem.Conformer(len(coords))
    for i, coord in enumerate(coords):
        x, y, z = coord
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))  # Set atom position
    mol.AddConformer(conf, assignId=True)  # Add conformer to the molecule
    return mol


"""
Molecular dataset processing script for generating sampled molecular conformations.

This script processes SDF files containing molecular structures and generates
samples of varying atom counts for each reference molecule. Outputs are saved
in both SDF and SMOL formats for downstream analysis.

Usage:
    python molecular_processing.py --input_file molecules.sdf --n_samples 50
"""

import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
from rdkit import Chem

# Configuration constants
DEFAULT_DATA_PATH = './data'
DEFAULT_OUTPUT_PATH = './output'
DEFAULT_DEVICE = 'cpu'
DEFAULT_BATCH_SIZE = 1
DEFAULT_N_SAMPLES = 100
DEFAULT_MIN_ATOMS = 40
DEFAULT_MAX_ATOMS = 80
DEFAULT_N_STEPS = 25

# File naming constants
REFERENCE_MOLECULE_PREFIX = "ref_mol"
SAMPLE_PREFIX = "sample"
SDF_FILENAME = "sampled_atoms.sdf"
SMOL_FILENAME = "sampled_atoms.smol"


def setup_argument_parser():
    """
    Setup command line argument parser for molecular dataset processing.

    Returns:
        argparse.ArgumentParser: Configured argument parser
    """
    parser = argparse.ArgumentParser(
        description="Process molecular datasets and generate conformational samples",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input/Output paths
    parser.add_argument('--data_path', type=str, default=DEFAULT_DATA_PATH,
                        help='Path to data directory containing input files')
    parser.add_argument('--input_file', type=str, required=True,
                        help='Name of input SDF file with molecular structures')
    parser.add_argument('--output_path', type=str, default=DEFAULT_OUTPUT_PATH,
                        help='Directory for saving processed outputs')

    # Processing parameters
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE,
                        help='Computing device (cpu/cuda)')
    parser.add_argument('--batch_size', type=int, default=DEFAULT_BATCH_SIZE,
                        help='Batch size for processing')

    # Sampling configuration
    parser.add_argument('--n_samples', type=int, default=DEFAULT_N_SAMPLES,
                        help='Number of samples to generate per atom count')
    parser.add_argument('--min_atoms', type=int, default=DEFAULT_MIN_ATOMS,
                        help='Minimum number of atoms in generated samples')
    parser.add_argument('--max_atoms', type=int, default=DEFAULT_MAX_ATOMS,
                        help='Maximum number of atoms in generated samples')
    parser.add_argument('--n_steps', type=int, default=DEFAULT_N_STEPS,
                        help='Number of steps in atom count range')
    parser.add_argument('--padding', action='store_true',
                        help='Enable molecular padding during processing')

    return parser


def load_reference_molecules(input_file_path):
    """
    Load reference molecules from an SDF file.

    Args:
        input_file_path (Path): Path to the SDF input file

    Returns:
        list: List of RDKit molecule objects

    Raises:
        FileNotFoundError: If input file doesn't exist
        ValueError: If no valid molecules found in file
    """
    if not input_file_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_file_path}")

    try:
        supplier = Chem.SDMolSupplier(str(input_file_path), removeHs=False)
        reference_molecules = [mol for mol in supplier if mol is not None]

        if not reference_molecules:
            raise ValueError("No valid molecules found in the input file")

        print(f"Successfully loaded {len(reference_molecules)} reference molecules")
        return reference_molecules

    except Exception as e:
        raise RuntimeError(f"Failed to load molecules from {input_file_path}: {e}")


def save_molecular_sample(sample_molecule, sample_directory):
    """
    Save a molecular sample in both SDF and SMOL formats.

    Args:
        sample_molecule: GeometricMol object to save
        sample_directory (Path): Directory to save the sample files
    """
    sample_directory.mkdir(exist_ok=True)

    # Save as SDF format
    sdf_output_path = sample_directory / SDF_FILENAME
    writer = Chem.SDWriter(str(sdf_output_path))
    coordinates = sample_molecule.coords.numpy()
    rdkit_molecule = create_dummy_molecule(coordinates)
    writer.write(rdkit_molecule)
    writer.close()

    # Save as SMOL format
    smol_output_path = sample_directory / SMOL_FILENAME
    batch = GeometricMolBatch.from_list([sample_molecule])
    dataset_bytes = batch.to_bytes()
    smol_output_path.write_bytes(dataset_bytes)


def process_single_reference_molecule(reference_molecule, molecule_index,
                                      output_base_path, args):
    """
    Process a single reference molecule and generate all its samples.

    Args:
        reference_molecule: RDKit molecule object to process
        molecule_index (int): Index of this molecule in the input file
        output_base_path (Path): Base output directory
        args: Command line arguments with sampling parameters

    Returns:
        int: Total number of samples generated for this molecule
    """
    print(f"\n--- Processing Reference Molecule {molecule_index + 1} ---")

    # Create dedicated directory for this reference molecule
    molecule_output_dir = output_base_path / f"{REFERENCE_MOLECULE_PREFIX}_{molecule_index}"
    molecule_output_dir.mkdir(exist_ok=True)

    # Add hydrogens to the reference molecule
    molecule_with_hydrogens = Chem.AddHs(reference_molecule, addCoords=True)

    # Generate range of atom counts to sample
    atom_count_values = np.linspace(args.min_atoms, args.max_atoms, args.n_steps, dtype=int)

    sample_counter = 0
    progress_description = f"Ref Mol {molecule_index + 1}"

    # Generate samples for each atom count
    for atom_count in tqdm(atom_count_values, desc=progress_description):
        for sample_number in range(args.n_samples):

            # Generate molecular sample with specified atom count
            sampled_molecule = GeometricMol.sampled_from_rdkit(
                molecule_with_hydrogens,
                size=int(atom_count),
                include_bonds=True
            )

            # Apply padding if requested
            if args.padding:
                sampled_molecule = GeometricMol.pad_molecule(
                    sampled_molecule, int(atom_count)
                )

            # Create unique directory for this sample
            sample_directory = molecule_output_dir / f"{SAMPLE_PREFIX}_{sample_counter}"

            # Save the sample in both formats
            save_molecular_sample(sampled_molecule, sample_directory)

            sample_counter += 1

    print(f"Generated {sample_counter} samples in: {molecule_output_dir}")
    return sample_counter


def main(args):
    """
    Main processing function for molecular dataset generation.

    Loads reference molecules from SDF file and generates conformational
    samples with varying atom counts. Saves results in organized directory
    structure with both SDF and SMOL formats.

    Args:
        args: Parsed command line arguments containing processing parameters
    """
    print("=== Molecular Dataset Processing ===")
    print(f"Input file: {args.input_file}")
    print(f"Data directory: {args.data_path}")
    print(f"Output directory: {args.output_path}")
    print(f"Device: {args.device}")
    print(f"Samples per atom count: {args.n_samples}")
    print(f"Atom range: {args.min_atoms}-{args.max_atoms} ({args.n_steps} steps)")
    print(f"Padding enabled: {args.padding}")
    print("-" * 50)

    # Prepare file paths
    input_file_path = Path(args.data_path) / args.input_file
    output_base_path = Path(args.output_path)

    try:
        # Load reference molecules from input file
        reference_molecules = load_reference_molecules(input_file_path)

        # Create output directory
        output_base_path.mkdir(parents=True, exist_ok=True)

        # Process each reference molecule
        total_samples_generated = 0
        for molecule_index, reference_molecule in enumerate(reference_molecules):
            samples_for_molecule = process_single_reference_molecule(
                reference_molecule,
                molecule_index,
                output_base_path,
                args
            )
            total_samples_generated += samples_for_molecule

        print(f"\n=== Processing Complete ===")
        print(f"Processed {len(reference_molecules)} reference molecules")
        print(f"Generated {total_samples_generated} total samples")
        print(f"All outputs saved to: {output_base_path}")

    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"Error during processing: {e}")
        return 1
    except Exception as e:
        print(f"Unexpected error occurred: {e}")
        return 1

    return 0


if __name__ == "__main__":
    argument_parser = setup_argument_parser()
    parsed_arguments = argument_parser.parse_args()
    exit_code = main(parsed_arguments)
    exit(exit_code)