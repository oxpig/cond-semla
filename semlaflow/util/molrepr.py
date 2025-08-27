from __future__ import annotations

import copy
import pickle
from pathlib import Path
from abc import ABC, abstractmethod
from typing_extensions import Self
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Union, Generic, TypeVar, Tuple, Optional

import torch
import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation
import random

from typing import List, Optional

import semlaflow.util.rdkit as smolRD
import semlaflow.util.functional as smolF
from semlaflow.util.tokeniser import Vocabulary
from semlaflow.util.utils_pharmacophores import getPharamacophoreCoords
from scipy.spatial.distance import cdist
from rdkit.Chem import BRICS
# Type aliases
_T = torch.Tensor
TDevice = Union[torch.device, str]
TCoord = Tuple[float, float, float]

# Generics
TSmolMol = TypeVar("TSmolMol", bound="SmolMol")

# Constants
PICKLE_PROTOCOL = 4


# **********************
# *** Util functions ***
# **********************
# def sample_diverse_pharmacophores(coords_with_families, k, min_dist=1.0):
#     """
#     Sample up to `k` pharmacophore features such that:
#     - Features from the same family must be at least `min_dist` apart.
#     - Features from different families can be any distance apart.
#
#     Returns:
#         List of selected indices (relative to original input order)
#     """
#     from scipy.spatial.distance import cdist
#     import numpy as np
#     import random
#
#     # Pair each entry with its original index
#     indexed_coords = list(enumerate(coords_with_families))
#     random.shuffle(indexed_coords)
#
#     selected = []
#     selected_by_family = {}
#     seen_coords = set()
#
#     for original_idx, entry in indexed_coords:
#         fam = entry['Family']
#         coord = np.array(entry['Coords'])
#         coord_key = tuple(np.round(coord, decimals=3))
#
#         # if coord_key in seen_coords:
#         #     continue
#
#         if fam not in selected_by_family:
#             selected.append(original_idx)
#             selected_by_family[fam] = [coord]
#             seen_coords.add(coord_key)
#         else:
#             dists = cdist([coord], selected_by_family[fam])[0]
#             if np.all(dists > min_dist):
#                 selected.append(original_idx)
#                 selected_by_family[fam].append(coord)
#
#         if len(selected) >= k:
#             break
#
#     return selected
# def sample_diverse_pharmacophores(coords_with_families, k, min_dist=1.0):
#     """
#     Sample up to `k` pharmacophore features such that:
#     - All selected features must be at least `min_dist` apart, regardless of family.
#
#     Returns:
#         List of selected indices (relative to original input order)
#     """
#     from scipy.spatial.distance import cdist
#     import numpy as np
#     import random
#
#     indexed_coords = list(enumerate(coords_with_families))
#     random.shuffle(indexed_coords)
#
#     selected = []
#     selected_coords = []
#
#     for original_idx, entry in indexed_coords:
#         coord = np.array(entry['Coords'])
#
#         if not selected_coords:
#             selected.append(original_idx)
#             selected_coords.append(coord)
#         else:
#             dists = cdist([coord], selected_coords)[0]
#             if np.all(dists >= min_dist):
#                 selected.append(original_idx)
#                 selected_coords.append(coord)
#
#         if len(selected) >= k:
#             break
#
#     return selected

def sample_diverse_pharmacophores(coords_with_families, k, min_dist=1.0, aromatic_min_dist=2.0):
    """
    Sample up to `k` pharmacophore features such that:
    - All selected features must be at least `min_dist` apart.
    - If either feature is aromatic, use `aromatic_min_dist` instead.

    Returns:
        List of selected indices (relative to original input order)
    """
    from scipy.spatial.distance import cdist
    import numpy as np
    import random

    indexed_coords = list(enumerate(coords_with_families))
    random.shuffle(indexed_coords)

    selected = []
    selected_coords = []
    selected_families = []

    for original_idx, entry in indexed_coords:
        coord = np.array(entry['Coords'])
        fam = entry['Family']

        if not selected_coords:
            selected.append(original_idx)
            selected_coords.append(coord)
            selected_families.append(fam)
        else:
            dists = cdist([coord], selected_coords)[0]
            valid = True
            for dist, other_fam in zip(dists, selected_families):
                # Use aromatic_min_dist if either feature is aromatic
                threshold = aromatic_min_dist if 'aromatic' in (fam.lower(), other_fam.lower()) else min_dist
                if dist < threshold:
                    valid = False
                    break
            if valid:
                selected.append(original_idx)
                selected_coords.append(coord)
                selected_families.append(fam)

        if len(selected) >= k:
            break

    return selected



def _check_type(obj, obj_type, name="object"):
    if not isinstance(obj, obj_type):
        raise TypeError(f"{name} must be an instance of {obj_type} or one of its subclasses, got {type(obj)}")


def _check_shape_len(tensor, allowed, name="object"):
    num_dims = len(tensor.size())
    allowed = [allowed] if isinstance(allowed, int) else allowed
    if num_dims not in allowed: 
        raise RuntimeError(f"Number of dimensions of {name} must be in {str(allowed)}, got {num_dims}")


def _check_shapes_equal(t1, t2, dims=None):
    if dims is None:
        if t1.size() != t2.size():
            raise RuntimeError(f"objects must have the same shape, got {t1.shape} and {t2.shape}")
        else:
            return

    if isinstance(dims, int):
        dims = [dims]

    t1_dims = [t1.size(dim) for dim in dims]
    t2_dims = [t2.size(dim) for dim in dims]
    if t1_dims != t2_dims:
        raise RuntimeError(f"Expected dimensions {str(dims)} to match, got {t1.size()} and {t2.size()}")


def _check_dim_shape(tensor, dim, allowed, name="object"):
    shape = tensor.size(dim)
    allowed = [allowed] if isinstance(allowed, int) else allowed
    if shape not in allowed:
        raise RuntimeError(f"Shape of {name} for dim {dim} must be in {allowed}")


def _check_dict_key(map, key, dict_name="dictionary"):
    if key not in map:
        raise RuntimeError(f"{dict_name} must contain key {key}")


# *************************
# *** MolRepr Interface ***
# *************************


class SmolMol(ABC):
    """Interface for molecule representations for the Smol library"""

    def __init__(self, str_id: str):
        self._str_id = str_id


    # *** Properties for molecule objects ***

    @property
    def str_id(self):
        return self.__str__()

    @property
    @abstractmethod
    def device(self) -> torch.device:
        pass

    @property
    @abstractmethod
    def seq_length(self) -> int:
        pass


    # *** Static constructor methods ***

    @staticmethod
    @abstractmethod
    def from_bytes(data: bytes) -> SmolMol:
        pass

    @staticmethod
    @abstractmethod
    def from_rdkit(rdkit, mol: Chem.rdchem.Mol, *args) -> SmolMol:
        pass


    # *** Conversion functions for molecule objects ***

    @abstractmethod
    def to_bytes(self) -> bytes:
        pass

    @abstractmethod
    def to_rdkit(self, *args) -> Chem.rdchem.Mol:
        pass


    # *** Other functionality for molecule objects ***

    @abstractmethod
    def _copy_with(self, *args) -> Self:
        pass


    # *** Interface util functions for all molecule representations ***

    def __len__(self):
        return self.seq_length

    def __str__(self):
        if self._str_id is not None:
            return self._str_id

        return super().__str__()

    # Note: only performs a shallow copy
    def copy(self) -> Self:
        return copy.copy(self)

    def to_device(self, device: TDevice) -> Self:
        obj_copy = self.copy()
        for attr_name in vars(self):
            value = getattr(self, attr_name, None)
            if value is not None and isinstance(value, _T):
                setattr(obj_copy, attr_name, value.to(device))

        return obj_copy


class SmolBatch(Sequence, Generic[TSmolMol]):
    """Abstract class for molecule batch representations for the Smol library"""

    # All subclasses must call super init
    def __init__(self, mols: list[TSmolMol], device: Optional[TDevice] = None):
        if len(mols) == 0:
            raise RuntimeError(f"Batch must be non-empty")

        if device is None:
            device = mols[0].device

        mols = [mol.to_device(device) for mol in mols]

        self._mols = mols
        self._device = torch.device(device)


    # *** Properties for molecular batches ***

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def seq_length(self) -> list[int]:
        return [mol.seq_length for mol in self._mols]

    @property
    def batch_size(self) -> int:
        return len(self._mols)

    @property
    @abstractmethod
    def mask(self) -> _T:
        pass


    # *** Sequence methods ***

    def __len__(self) -> int:
        return self.batch_size

    def __getitem__(self, item: int) -> TSmolMol:
        return self._mols[item]


    # *** Default methods which may need overriden ***

    def to_bytes(self) -> bytes:
        mol_bytes = [mol.to_bytes() for mol in self._mols]
        return pickle.dumps(mol_bytes)

    def to_list(self) -> list[TSmolMol]:
        return self._mols

    def apply(self, fn: Callable[[TSmolMol, int], TSmolMol]) -> Self:
        applied = [fn(mol, idx) for idx, mol in enumerate(self._mols)]
        [_check_type(mol, SmolMol, "apply result") for mol in applied]
        return self.from_list(applied)

    def copy(self) -> Self:
        # Only performs shallow copy on individual mols
        mol_copies = [mol.copy() for mol in self._mols]
        return self.from_list(mol_copies)

    def to_device(self, device: TDevice) -> Self:
        applied = [mol.to_device(device) for mol in self._mols]
        return self.from_list(applied)

    @classmethod
    def collate(cls, batches: list[SmolBatch]) -> Self:
        all_mols = [mol for batch in batches for mol in batch]
        return cls.from_list(all_mols)


    # *** Abstract methods for batches ***

    @staticmethod
    @abstractmethod
    def from_bytes(data: bytes) -> SmolBatch:
        pass

    @staticmethod
    @abstractmethod
    def from_list(mols: list[TSmolMol]) -> SmolBatch:
        pass

    @staticmethod
    @abstractmethod
    def from_tensors(*tensors: _T) -> SmolBatch:
        pass

    @staticmethod
    @abstractmethod
    def load(save_dir: str, lazy: bool = False) -> SmolBatch:
        pass

    @abstractmethod
    def save(self, save_dir: str, shards: int = 0, threads: int = 0) -> None:
        pass


# *******************************
# *** MolRepr Implementations ***
# *******************************


# TODO remove distributions for atomics
# TODO documentation
class GeometricMol(SmolMol):
    def __init__(
        self,
        coords: _T,
        atomics: _T,
        bond_indices: Optional[_T] = None,
        bond_types: Optional[_T] = None,
        charges: Optional[_T] = None,
        device: Optional[TDevice] = None,
        is_mmap: bool = False,
        str_id: Optional[str] = None,
        frag_mask: Optional[str] = None
    ):
        # Check that each tensor has correct number of dimensions
        _check_shape_len(coords, 2, "coords")

        _check_shape_len(atomics, [1, 2], "atomics")
        _check_shapes_equal(coords, atomics, 0)

        if bond_indices is None and bond_types is not None:
            raise ValueError("bond_indices must be provided if bond_types are provided.")

        # Create an empty edge list if bonds are not provided
        # Or assume single bonds if bond_indices is provided but bond_types is not
        bond_indices = torch.tensor([[]] * 2).T if bond_indices is None else bond_indices
        bond_types = torch.tensor([1] * bond_indices.size(0)) if bond_types is None else bond_types

        _check_shape_len(bond_indices, 2, "bond indices")
        _check_dim_shape(bond_indices, 1, 2, "bond indices")

        _check_shape_len(bond_types, [1, 2], "bond types")
        _check_shapes_equal(bond_indices, bond_types, 0)

        charges = torch.zeros(coords.size(0)) if charges is None else charges

        _check_shape_len(charges, 1, "charges")
        _check_shapes_equal(coords, charges, 0)

        device = coords.device if device is None else torch.device(device)

        self._coords = coords
        self._atomics = atomics
        self._bond_indices = bond_indices
        self._bond_types = bond_types
        self._charges = charges
        self._device = device

        if frag_mask is None:
            frag_mask = torch.ones(coords.size(0), dtype=torch.bool)
        self._frag_mask = frag_mask.to(device)

        # If the data are not stored in mmap tensors, then convert to expected type and move to device
        if not is_mmap:
            # Use float if atomics is a distribution over atomic numbers
            atomics = atomics.float() if len(atomics.size()) == 2 else atomics.long()
            bond_types = bond_types.float() if len(bond_types.size()) == 2 else bond_types.long()

            self._atomics = atomics.to(device)
            self._coords = coords.float().to(device)
            self._bond_indices = bond_indices.long().to(device)
            self._charges = charges.long().to(device)

        super().__init__(str_id)


    # *** General Properties ***
    # Mask property
    @property
    def frag_mask(self) -> _T:
        return self._frag_mask
    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def seq_length(self) -> int:
        return self._coords.shape[0]


    # *** Geometric Specific Properties ***

    @property
    def coords(self) -> _T:
        return self._coords.float().to(self._device)

    @property
    def atomics(self) -> _T:
        if len(self._atomics.size()) == 2:
            return self._atomics.float().to(self._device)

        return self._atomics.long().to(self._device)

    @property
    def bond_indices(self) -> _T:
        return self._bond_indices.long().to(self._device)

    @property
    def bond_types(self) -> _T:
        if len(self._bond_types.size()) == 2:
            return self._bond_types.float().to(self._device)

        return self._bond_types.long().to(self._device)

    @property
    def bonds(self) -> _T:
        bond_types = self.bond_types
        if len(bond_types.size()) == 2:
            bond_types = torch.argmax(bond_types, dim=-1)

        return torch.cat((self.bond_indices, bond_types.unsqueeze(1)), dim=-1)

    @property
    def charges(self) -> _T:
        return self._charges.long().to(self._device)

    # Note: this will always return a symmetric NxN matrix
    @property
    def adjacency(self) -> _T:
        bond_indices = self.bond_indices
        bond_types = self.bond_types
        return smolF.adj_from_edges(bond_indices, bond_types, self.seq_length, symmetric=True)

    @property
    def com(self):
        return self.coords.sum(dim=0) / self.seq_length


    # *** Interface Methods ***

    # TODO allow data to not have all dict keys
    @staticmethod
    def from_bytes(data: bytes) -> GeometricMol:
        obj = pickle.loads(data)

        _check_type(obj, dict, "unpickled object")
        _check_dict_key(obj, "coords")
        _check_dict_key(obj, "atomics")
        # _check_dict_key(obj, "bonds")
        _check_dict_key(obj, "charges")
        _check_dict_key(obj, "device")
        _check_dict_key(obj, "id")

        if obj.get("bond_types") is not None:
            bond_indices = obj["bond_indices"]
            bond_types = obj["bond_types"]

        else:
            # Support for an older representation of the bonds
            bonds = obj["bonds"]
            bond_indices = bonds[:, :2]
            bond_types = bonds[:, 2]

        if obj.get("frag_mask") is not None:
            frag_mask = obj["frag_mask"]
        else:
            frag_mask = None

        mol = GeometricMol(
            obj["coords"],
            obj["atomics"],
            bond_indices=bond_indices,
            bond_types=bond_types,
            charges=obj["charges"],
            device=obj["device"],
            is_mmap=False,
            str_id=obj["id"],
            frag_mask=frag_mask
        )
        return mol

    # Note: currently only uses the default conformer for mol
    @staticmethod
    def from_rdkit(mol: Chem.rdchem.Mol) -> GeometricMol:
        # TODO handle this better - maybe create 3D info if not provided, with a warning
        if mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
            raise RuntimeError(f"The default conformer must have 3D coordinates")

        conf = mol.GetConformer()
        smiles = smolRD.smiles_from_mol(mol)

        coords = np.array(conf.GetPositions())
        atomics = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]

        bonds = []
        for bond in mol.GetBonds():
            bond_start = bond.GetBeginAtomIdx()
            bond_end = bond.GetEndAtomIdx()
    
            # TODO perhaps print a warning but just don't add the bond?
            bond_type = smolRD.BOND_IDX_MAP.get(bond.GetBondType())
            if bond_type is None:
                raise NotImplementedError(f"Unsupported bond type {bond.GetBondType()}")

            bonds.append([bond_start, bond_end, bond_type])

        coords = torch.tensor(coords)
        atomics = torch.tensor(atomics)
        bonds = torch.tensor(bonds)
        charges = torch.tensor(charges)

        bond_indices = bonds[:, :2]
        bond_types = bonds[:, 2]

        mol = GeometricMol(coords, atomics, bond_indices, bond_types, charges=charges, str_id=smiles)
        return mol

    def from_rdkit_with_external_pharma(
            mol: Chem.rdchem.Mol,
            external_coords: List[List[float]],
            size: Optional[int],
            include_bonds: bool = False,
            match_tolerance: float = 0.1
    ) -> GeometricMol:
        if mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
            raise RuntimeError("The default conformer must have 3D coordinates")

        new_feats_dict, idxsDict, allCoords = getPharamacophoreCoords(mol)

        features = [np.atleast_1d(arr).tolist() for arr_list in idxsDict.values() for arr in arr_list]
        coords_with_families_list = [
            {'Coords': np.array(coord), 'Family': family}
            for coord, family in zip(allCoords['Coords'], allCoords['Family'])
        ]

        # Match external coords to extracted pharmacophore coords
        # matched_indices = []
        # for ext_coord in external_coords:
        #     ext_coord = np.array(ext_coord)
        #     distances = [np.linalg.norm(ext_coord - feat['Coords']) for feat in coords_with_families_list]
        #     closest_idx = int(np.argmin(distances))
        #     matched_indices.append(closest_idx)

        matched_indices = [31, 30, 44, 42, 20, 3, 25, 11, 38, 50, 51, 54, 58, 68, 61, 54, 58, 68, 61, 118, 112, 77, 124, 0, 3, 11, 14]

        if not matched_indices:
            raise ValueError("No matching pharmacophore features found for provided coordinates.")

        sampled_features = [features[i] for i in matched_indices]
        pharm_indices = sorted(set(i for group in sampled_features for i in group))

        conf = mol.GetConformer()
        smiles = smolRD.smiles_from_mol(mol)

        coords = np.array(conf.GetPositions())
        atomics = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]

        bonds = []
        if include_bonds:
            for bond in mol.GetBonds():
                bond_start = bond.GetBeginAtomIdx()
                bond_end = bond.GetEndAtomIdx()
                bond_type = smolRD.BOND_IDX_MAP.get(bond.GetBondType())
                if bond_type is None:
                    raise NotImplementedError(f"Unsupported bond type {bond.GetBondType()}")
                bonds.append([bond_start, bond_end, bond_type])

        num_atoms = len(atomics)
        if size is None or size >= num_atoms:
            sampled_indices = list(range(num_atoms))
        else:
            sampled_indices = list(pharm_indices)
            remaining = list(set(range(num_atoms)) - set(sampled_indices))
            random.shuffle(remaining)
            min_distance = 1.
            sampled_indices = pharm_indices
            for idx in remaining:
                if len(sampled_indices) >= size:
                    break
                if all(np.linalg.norm(coords[idx] - coords[other]) >= min_distance for other in sampled_indices):
                    sampled_indices.append(idx)

        sampled_indices = sorted(sampled_indices)

        coords = coords[sampled_indices]
        atomics = [atomics[i] for i in sampled_indices]
        charges = [charges[i] for i in sampled_indices]

        if include_bonds:
            idx_map = {old_idx: new_idx for new_idx, old_idx in enumerate(sampled_indices)}
            bonds_filtered = [
                (idx_map[i], idx_map[j], btype)
                for i, j, btype in bonds
                if i in idx_map and j in idx_map
            ]
            if bonds_filtered:
                bond_arr = torch.tensor(bonds_filtered, dtype=torch.long)
                bond_indices = bond_arr[:, :2]
                bond_types = bond_arr[:, 2]
            else:
                bond_indices = torch.empty((0, 2), dtype=torch.long)
                bond_types = torch.empty((0,), dtype=torch.long)

        coords = torch.tensor(coords)
        atomics = torch.tensor(atomics)
        charges = torch.tensor(charges)

        if include_bonds:
            mol = GeometricMol(coords, atomics, bond_indices, bond_types, charges=charges, str_id=smiles)
        else:
            mol = GeometricMol(coords, atomics, charges=charges, str_id=smiles)

        return mol


    @staticmethod
    def sampled_from_rdkit_with_BRICKS(
            mol: Chem.Mol,
            size: Optional[int],
            include_bonds: bool = False,
            min_dist: float = 2.,
            pharma_percent: float = 1.0
    ) -> GeometricMol:
        if mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
            raise RuntimeError("Molecule must have a 3D conformer")

        import networkx as nx

        # Step 1: Identify BRICS bonds
        brics_bonds = BRICS.FindBRICSBonds(mol)
        brics_bond_indices = [(a1, a2) for ((a1, a2), _) in brics_bonds]

        # Step 2: Build graph of atoms excluding BRICS bonds
        G = nx.Graph()
        G.add_nodes_from(range(mol.GetNumAtoms()))
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (i, j) not in brics_bond_indices and (j, i) not in brics_bond_indices:
                G.add_edge(i, j)

        # Step 3: Get connected components (fragments)
        frag_atom_sets = list(nx.connected_components(G))

        # Step 2: Compute centroids for each fragment
        conf = mol.GetConformer()

        def get_centroid(atom_indices):
            coords = np.array([conf.GetAtomPosition(i) for i in atom_indices])
            return coords.mean(axis=0)

        frag_centroids = [get_centroid(frag_atoms) for frag_atoms in frag_atom_sets]

        # Step 3: Farthest point sampling based on centroid distance
        selected_fragments = []
        selected_atom_indices = set()
        if frag_centroids:

            start_idx = random.randint(0, len(frag_centroids) - 1)
            selected_fragments.append(start_idx)
            selected_atom_indices.update(frag_atom_sets[start_idx])

            while True:
                remaining = [i for i in range(len(frag_centroids)) if i not in selected_fragments]
                if not remaining or (size is not None and len(selected_atom_indices) >= size):
                    break
                dists = [min(np.linalg.norm(frag_centroids[i] - frag_centroids[j]) for j in selected_fragments) for i in
                         remaining]
                max_dist = max(dists)
                if max_dist < min_dist:
                    break
                next_idx = remaining[np.argmax(dists)]
                selected_fragments.append(next_idx)
                selected_atom_indices.update(frag_atom_sets[next_idx])
                if size is not None and len(selected_atom_indices) >= size:
                    break

        selected_atom_indices = sorted(selected_atom_indices)
        if size is not None and len(selected_atom_indices) > size:
            selected_atom_indices = selected_atom_indices[:size]

        # Step 6: Extract coordinates and atom info
        conf = mol.GetConformer()
        coords = np.array(conf.GetPositions())[selected_atom_indices]
        atomics = [mol.GetAtomWithIdx(i).GetAtomicNum() for i in selected_atom_indices]
        charges = [mol.GetAtomWithIdx(i).GetFormalCharge() for i in selected_atom_indices]

        # Step 7: Bonds (optional)
        if include_bonds:
            idx_map = {old_idx: new_idx for new_idx, old_idx in enumerate(selected_atom_indices)}
            bonds = []
            for bond in mol.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                if i in idx_map and j in idx_map:
                    bond_type = smolRD.BOND_IDX_MAP.get(bond.GetBondType())
                    if bond_type is not None:
                        bonds.append((idx_map[i], idx_map[j], bond_type))
            bond_arr = torch.tensor(bonds, dtype=torch.long) if bonds else torch.empty((0, 3), dtype=torch.long)
            bond_indices = bond_arr[:, :2]
            bond_types = bond_arr[:, 2]
        else:
            bond_indices = bond_types = None

        # Step 8: Build GeometricMol
        coords = torch.tensor(coords)
        atomics = torch.tensor(atomics)
        charges = torch.tensor(charges)

        if include_bonds:
            return GeometricMol(coords, atomics, bond_indices, bond_types, charges=charges,
                                str_id=smolRD.smiles_from_mol(mol))
        else:
            return GeometricMol(coords, atomics, charges=charges, str_id=smolRD.smiles_from_mol(mol))

    @staticmethod
    def sampled_from_rdkit(mol: Chem.rdchem.Mol, size: Optional[int], include_bonds: bool = False, pharma_percent: float = 1.0) -> GeometricMol:
        # TODO handle this better - maybe create 3D info if not provided, with a warning
        if mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
            raise RuntimeError(f"The default conformer must have 3D coordinates")

        new_feats_dict, idxsDict, allCoords = getPharamacophoreCoords(mol)


        features = [np.atleast_1d(arr).tolist() for arr_list in idxsDict.values() for arr in arr_list]
        # feature_coords = [np.array(coord) for coord in allCoords['Coords']]
        coords_with_families_list = [
            {'Coords': coord, 'Family': family}
            for coord, family in zip(allCoords['Coords'], allCoords['Family'])
        ]

        # Step 2: sample N pharmacophore features
        selected_idx = sample_diverse_pharmacophores(coords_with_families_list, k=int(len(features) * pharma_percent), min_dist=1.0)
        sampled_features = [features[i] for i in selected_idx]
        # Step 3: get the atoms involved in the sampled features
        pharm_indices = sorted(set(i for group in sampled_features for i in group))

        conf = mol.GetConformer()
        smiles = smolRD.smiles_from_mol(mol)

        coords = np.array(conf.GetPositions())
        atomics = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]

        bonds = []
        if include_bonds:
            for bond in mol.GetBonds():
                bond_start = bond.GetBeginAtomIdx()
                bond_end = bond.GetEndAtomIdx()

                # TODO perhaps print a warning but just don't add the bond?
                bond_type = smolRD.BOND_IDX_MAP.get(bond.GetBondType())
                if bond_type is None:
                    raise NotImplementedError(f"Unsupported bond type {bond.GetBondType()}")

                bonds.append([bond_start, bond_end, bond_type])

        # If size is None or exceeds the number of atoms, use all atoms
        num_atoms = len(atomics)
        if size is None or size >= num_atoms:
            sampled_indices = list(range(num_atoms))
        else:
            # always include pharmacophore atoms first
            k_pharm = len(pharm_indices)
            if k_pharm >= size:
                # sampled_indices = pharm_indices[:size]
                sampled_indices = random.sample(pharm_indices, size)
            else:
                # choose random additional atoms beyond pharm_indices
                remaining = list(set(range(num_atoms)) - set(pharm_indices))
                random.shuffle(remaining)
                min_distance = 1.
                sampled_indices = pharm_indices
                for idx in remaining:
                    if len(sampled_indices) >= size:
                        break
                    if all(np.linalg.norm(coords[idx] - coords[other]) >= min_distance for other in sampled_indices):
                     sampled_indices.append(idx)

                # extra = random.sample(remaining, size - k_pharm)
                # sampled_indices = pharm_indices + extra

        # Sort indices to preserve relative order
        sampled_indices = sorted(sampled_indices)

        # Subset the arrays based on the sampled indices
        coords = coords[sampled_indices]
        atomics = [atomics[i] for i in sampled_indices]
        charges = [charges[i] for i in sampled_indices]

        # Build the sampled bond list if requested
        if include_bonds:
            idx_map = {old_idx: new_idx for new_idx, old_idx in enumerate(sampled_indices)}

            bonds_filtered = []
            for i, j, btype in bonds:
                if i in idx_map and j in idx_map:
                    bonds_filtered.append((idx_map[i], idx_map[j], btype))
            if bonds_filtered:
                bond_arr = torch.tensor(bonds_filtered, dtype=torch.long)
                bond_indices = bond_arr[:, :2]
                bond_types = bond_arr[:, 2]
            else:
                bond_indices = torch.empty((0, 2), dtype=torch.long)
                bond_types = torch.empty((0,), dtype=torch.long)


        coords = torch.tensor(coords)
        atomics = torch.tensor(atomics)
        bonds = torch.tensor(bonds)
        charges = torch.tensor(charges)

        if include_bonds:
            mol = GeometricMol(coords, atomics, bond_indices, bond_types, charges=charges, str_id=smiles)
        else:
            mol = GeometricMol(coords, atomics, charges=charges, str_id=smiles)
        return mol
    @staticmethod
    def pad_molecule(molecule: GeometricMol, target_size: int) -> GeometricMol:
        """
        Pads a GeometricMol to match the target size in terms of atoms.
        Adds zeros to atomics, charges, coordinates, and bonds.
        """
        current_size = molecule.coords.shape[0]

        # No padding needed
        if current_size >= target_size:
            mask = torch.ones(current_size, dtype=torch.bool)
            return molecule._copy_with(frag_mask=mask)

        padding_size = (target_size - current_size)
        # Create padding
        padding_coords = torch.zeros((padding_size, molecule.coords.shape[1]))
        coords = torch.cat([molecule.coords, padding_coords], dim=0)

        padding_atomics = torch.zeros(padding_size, dtype=torch.long)
        atomics = torch.cat([molecule.atomics, padding_atomics], dim=0)

        padding_charges = torch.zeros(padding_size, dtype=torch.long)
        charges = torch.cat([molecule.charges, padding_charges], dim=0)

        # Pad bond indices
        num_existing_bonds = molecule.bond_indices.shape[0]
        bond_padding_size = padding_size

        if num_existing_bonds > 0:
            bond_indices_padding = torch.zeros((bond_padding_size, molecule.bond_indices.shape[1]), dtype=torch.long)
            bond_indices = torch.cat([molecule.bond_indices, bond_indices_padding], dim=0)

            bond_types_padding = torch.zeros((bond_padding_size), dtype=torch.float)
            bond_types = torch.cat([molecule.bond_types, bond_types_padding], dim=0)
        else:
            bond_indices = torch.zeros((bond_padding_size, 2), dtype=torch.long)
            bond_types = torch.zeros((bond_padding_size, 1), dtype=torch.float)

        # bond_indices = molecule.bond_indices
        # bond_types = molecule.bond_types

        # Create the mask field
        frag_mask = torch.cat(
            [torch.ones(current_size, dtype=torch.bool), torch.zeros(padding_size, dtype=torch.bool)],
            dim=0)

        # Return the padded molecule with mask
        return molecule._copy_with(coords=coords, atomics=atomics, bond_indices=bond_indices, bond_types=bond_types,
                                   charges=charges, frag_mask=frag_mask)

    def to_bytes(self) -> bytes:
        dict_repr = {
            "coords": self.coords,
            "atomics": self.atomics,
            "bond_indices": self.bond_indices,
            "bond_types": self.bond_types,
            "charges": self.charges,
            "device": str(self.device),
            "id": self._str_id,
            "frag_mask":self.frag_mask
        }
        byte_obj = pickle.dumps(dict_repr, protocol=PICKLE_PROTOCOL)
        return byte_obj

    def to_rdkit(self, vocab: Vocabulary, sanitise: bool = False) -> Chem.rdchem.Mol:
        if len(self.atomics.size()) == 2:
            vocab_indices = torch.argmax(self.atomics, dim=1).tolist()
            tokens = vocab.tokens_from_indices(vocab_indices)

        else:
            atomics = self.atomics.tolist()
            tokens = [smolRD.PT.symbol_from_atomic(a) for a in atomics]

        coords = self.coords.numpy()
        bonds = self.bonds.numpy()
        charges = self.charges.numpy()

        mol = smolRD.mol_from_atoms(coords, tokens, bonds, charges, sanitise=sanitise)
        return mol

    def _copy_with(
        self,
        coords: Optional[_T] = None,
        atomics: Optional[_T] = None,
        bond_indices: Optional[_T] = None,
        bond_types: Optional[_T] = None,
        charges: Optional[_T] = None,
        frag_mask: Optional[_T] = None
    ) -> GeometricMol:

        coords = self.coords if coords is None else coords
        atomics = self.atomics if atomics is None else atomics
        bond_indices = self.bond_indices if bond_indices is None else bond_indices
        bond_types = self.bond_types if bond_types is None else bond_types
        charges = self.charges if charges is None else charges
        frag_mask = self.frag_mask if frag_mask is None else frag_mask

        obj = GeometricMol(
            coords,
            atomics,
            bond_indices=bond_indices,
            bond_types=bond_types,
            charges=charges,
            device=self.device,
            is_mmap=False,
            str_id=self._str_id,
            frag_mask=frag_mask
        )
        return obj

    # TODO add tests
    def permute(self, indices: list[int]) -> GeometricMol:
        """Used for permuting atom order. Can also be used for taking a subset of atoms but not duplicating."""

        if len(set(indices)) != len(indices):
            raise ValueError(f"Indices list cannot contain duplicates.")

        if max(indices) >= self.seq_length:
            raise ValueError(f"Index {max(indices)} is out of bounds for molecule with {self.seq_length} atoms.")

        indices = torch.tensor(indices)

        coords = self.coords[indices]
        atomics = self.atomics[indices]
        charges = self.charges[indices]

        # Relabel bond from and to indices with new indices
        from_idxs = self.bond_indices[:, 0].clone()
        to_idxs = self.bond_indices[:, 1].clone()
        curr_indices = torch.arange(indices.size(0))

        old_from, new_from = torch.nonzero(from_idxs.unsqueeze(1) == curr_indices, as_tuple=True)
        old_to, new_to = torch.nonzero(to_idxs.unsqueeze(1) == curr_indices, as_tuple=True)

        from_idxs[old_from] = indices[new_from]
        to_idxs[old_to] = indices[new_to]

        # Remove bonds whose indices do not appear in new indices list
        bond_idxs = torch.cat((from_idxs.unsqueeze(-1), to_idxs.unsqueeze(-1)), dim=-1)
        mask = bond_idxs.unsqueeze(-1) == indices.view(1, 1, -1)
        mask = ~(~mask.any(dim=-1)).any(dim=-1)
        bond_indices = bond_idxs[mask]
        bond_types = self.bond_types[mask]

        mol_copy = self._copy_with(
            coords=coords,
            atomics=atomics,
            bond_indices=bond_indices,
            bond_types=bond_types,
            charges=charges
        )
        return mol_copy


    # *** Geometric Specific Methods ***

    def zero_com(self) -> GeometricMol:
        shifted = self.coords - self.com.unsqueeze(0)
        return self._copy_with(coords=shifted)

    def rotate(self, rotation: Union[Rotation, TCoord]) -> GeometricMol:
        rotated = smolF.rotate(self.coords, rotation)
        return self._copy_with(coords=rotated)

    def shift(self, shift: Union[float, TCoord]) -> GeometricMol:
        shift_tensor = torch.tensor(shift).view(1, -1)
        shifted = self.coords + shift_tensor
        return self._copy_with(coords=shifted)

    def scale(self, scale: float) -> GeometricMol:
        scaled = self.coords * scale
        return self._copy_with(coords=scaled)


class GeometricMolBatch(SmolBatch[GeometricMol]):
    def __init__(self, mols: list[GeometricMol], device: Optional[TDevice] = None):
        for mol in mols:
            _check_type(mol, GeometricMol, "molecule object")

        super().__init__(mols, device)

        # Cache for batched tensors
        self._coords = None
        self._mask = None
        self._atomics = None
        self._bond_indices = None
        self._bond_types = None
        self._bonds = None
        self._charges = None


    # *** General Properties ***

    @property
    def frag_mask(self) -> _T:
        """Fragment-specific mask."""
        if self._frag_mask is None:
            masks = [mol.frag_mask for mol in self._mols]
            self._frag_mask = smolF.pad_tensors(masks)

        return self._frag_mask
    @property
    def mask(self) -> _T:
        if self._mask is None:
            masks = [torch.ones(mol.seq_length) for mol in self._mols]
            self._mask = smolF.pad_tensors(masks)

        return self._mask


    # *** Geometric Specific Properties ***

    @property
    def coords(self) -> _T:
        if self._coords is None:
            coords = [mol.coords for mol in self._mols]
            self._coords = smolF.pad_tensors(coords)

        return self._coords

    @property
    def atomics(self) -> _T:
        if self._atomics is None:
            atomics = [mol.atomics for mol in self._mols]
            self._atomics = smolF.pad_tensors(atomics)

        return self._atomics

    @property
    def bond_indices(self) -> _T:
        if self._bond_indices is None:
            bond_indices = [mol.bond_indices for mol in self._mols]
            self._bond_indices = smolF.pad_tensors(bond_indices)

        return self._bond_indices

    @property
    def bond_types(self) -> _T:
        if self._bond_types is None:
            bond_types = [mol.bond_types for mol in self._mols]
            self._bond_types = smolF.pad_tensors(bond_types)

        return self._bond_types

    @property
    def bonds(self) -> _T:
        if self._bonds is None:
            bonds = [mol.bonds for mol in self._mols]
            self._bonds = smolF.pad_tensors(bonds)

        return self._bonds

    @property
    def charges(self) -> _T:
        if self._charges is None:
            charges = [mol.charges for mol in self._mols]
            self._charges = smolF.pad_tensors(charges)

        return self._charges

    @property
    def adjacency(self) -> _T:
        n_atoms = max(self.seq_length)
        adjs = [smolF.adj_from_edges(mol.bond_indices, mol.bond_types, n_atoms, symmetric=True) for mol in self._mols]
        return torch.stack(adjs)

    @property
    def com(self) -> _T:
        return smolF.calc_com(self.coords, node_mask=self.mask)


    # *** Interface Methods ***

    @staticmethod
    def from_bytes(data: bytes) -> GeometricMolBatch:
        mols = [GeometricMol.from_bytes(mol_bytes) for mol_bytes in pickle.loads(data)]
        return GeometricMolBatch.from_list(mols)

    @staticmethod
    def from_list(mols: list[GeometricMol]) -> GeometricMolBatch:
        return GeometricMolBatch(mols)

    # TODO add bonds and charges
    @staticmethod
    def from_tensors(
        coords: _T,
        atomics: Optional[_T] = None,
        num_atoms: Optional[_T] = None,
        is_mmap: bool = False
    ) -> GeometricMolBatch:

        _check_shape_len(coords, 3, "coords")

        if atomics is not None:
            _check_shape_len(atomics, [2, 3], "atomics")
            _check_shapes_equal(coords, atomics, [0, 1])

        if num_atoms is not None:
            _check_shape_len(num_atoms, 1, "num_atoms")
            _check_shapes_equal(coords, num_atoms, 0)

        device = coords.device
        batch_size, max_atoms = coords.size()[:2]

        num_atoms = torch.tensor([max_atoms] * batch_size) if num_atoms is None else num_atoms
        seq_lens = num_atoms.int().tolist()

        mols = []
        for idx in range(coords.size(0)):
            mol_coords = coords[idx, :seq_lens[idx]]
            mol_types = atomics[idx, :seq_lens[idx]] if atomics is not None else None
            mol = GeometricMol(mol_coords, mol_types, device=device, is_mmap=is_mmap)
            mols.append(mol)

        batch = GeometricMolBatch(mols, device)

        # Put all tensors on same device and set batched tensor cache if they are not mem mapped
        if not is_mmap:

            # Use float if types is a distribution over atom types
            if atomics is not None:
                if len(atomics.size()) == 3:
                    atomics = atomics.float().to(device)
                else:
                    atomics = atomics.long().to(device)

            batch._atomics = atomics
            batch._coords = coords.float().to(device)

        return batch

    @staticmethod
    def load(save_dir: str, lazy: bool = False) -> GeometricMolBatch:
        save_path = Path(save_dir)

        if not save_path.exists() or not save_path.is_dir():
            raise RuntimeError(f"Folder {save_dir} does not exist.")

        batches = []
        curr_folders = [save_path]

        while len(curr_folders) != 0:
            curr_path = curr_folders[0]
            if (curr_path / "atoms.npy").exists():
                batch = GeometricMolBatch._load_batch(curr_path, lazy=lazy)
                batches.append(batch)

            children = [path for path in curr_path.iterdir() if path.is_dir()]
            curr_folders = curr_folders[1:]
            curr_folders.extend(children)

        collated = GeometricMolBatch.collate(batches)
        return collated

    def save(self, save_dir: Union[str, Path], shards: int = 0, threads: int = 0) -> None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        if shards is None or shards <= 0:
            return self._save_batch(self, save_path)

        items_per_shard = (len(self) // shards) + 1
        start_idxs = [idx * items_per_shard for idx in range(shards)]
        end_idxs = [(idx + 1) * items_per_shard for idx in range(shards)]
        end_idxs[-1] = len(self)

        batches = [self._mols[s_idx:e_idx] for s_idx, e_idx in zip(start_idxs, end_idxs)]
        batches = [GeometricMolBatch.from_list(batch_list) for batch_list in batches]

        f_len = len(str(shards - 1))
        dir_names = [f"{str(b_idx):0{f_len}}_n{str(b.batch_size)}" for b_idx, b in enumerate(batches)]
        save_paths = [save_path / name for name in dir_names]

        if threads is not None and threads > 0:
            executor = ThreadPoolExecutor(threads)
            futures = [executor.submit(self._save_batch, b, path) for b, path in zip(batches, save_paths)]
            [future.result() for future in futures]

        else:
            [self._save_batch(batch, path) for batch, path in zip(batches, save_paths)]


    # *** Geometric Specific Methods ***

    def zero_com(self) -> GeometricMolBatch:
        shifted = self.coords - self.com
        shifted = shifted * self.mask.unsqueeze(2)
        return self._from_coords(shifted)

    def rotate(self, rotation: Union[Rotation, TCoord]) -> GeometricMolBatch:
        return self.apply(lambda mol, idx: mol.rotate(rotation))

    def shift(self, shift: TCoord) -> GeometricMolBatch:
        shift_tensor = torch.tensor(shift).view(1, 1, -1)
        shifted = (self.coords + shift_tensor) * self.mask.unsqueeze(2)
        return self._from_coords(shifted)

    def scale(self, scale: float) -> GeometricMolBatch:
        scaled = (self.coords * scale) * self.mask.unsqueeze(2)
        return self._from_coords(scaled)


    # *** Util Methods ***

    def _from_coords(self, coords: _T) -> GeometricMolBatch:
        _check_shape_len(coords, 3, "coords")
        _check_shapes_equal(coords, self.coords, [0, 1, 2])

        if coords.size(0) != self.batch_size:
            raise RuntimeError(f"coords batch size must be the same as self batch size")

        if coords.size(1) != max(self.seq_length):
            raise RuntimeError(f"coords num atoms must be the same as largest molecule")

        coords = coords.float().to(self.device)

        mol_coords = [cs[:num_atoms, :] for cs, num_atoms in zip(list(coords), self.seq_length)]
        mols = [mol._copy_with(coords=cs) for mol, cs in zip(self._mols, mol_coords)]
        batch = GeometricMolBatch(mols)

        # Set the cache for the tensors that have already been created
        batch._coords = coords
        batch._mask = self.mask if self._mask is not None else None
        batch._atomics = self.atomics if self._atomics is not None else None
        batch._bonds = self.bonds if self._bonds is not None else None

        return batch

    # TODO add bonds and charges
    @staticmethod
    def _load_batch(batch_dir: Path, lazy: bool) -> GeometricMolBatch:
        mmap_mode = "r+" if lazy else None

        num_atoms_arr = np.load(batch_dir / "atoms.npy")
        num_atoms = torch.tensor(num_atoms_arr)

        # torch now supports loading mmap tensors but np mmap seems a lot more mature and creating a tensor from a
        # mmap array using from_numpy() preserves the mmap array without reading in the data until required
        coords_arr = np.load(batch_dir / "coords.npy", mmap_mode=mmap_mode)
        coords = torch.from_numpy(coords_arr)

        atomics_arr = np.load(batch_dir / "atomics.npy", mmap_mode=mmap_mode)
        atomics = torch.from_numpy(atomics_arr)

        bonds = None

        # bonds_path = batch_dir / "bonds.npy"
        # if edges_path.exists():
        #     bonds_arr = np.load(bonds_path, mmap_mode=mmap_mode)
        #     bonds = torch.from_numpy(bonds_arr)

        batch = GeometricMolBatch.from_tensors(coords, atomics, num_atoms, is_mmap=lazy)
        return batch

    @staticmethod
    def _save_batch(batch, save_path: Path) -> None:
        save_path.mkdir(exist_ok=True, parents=True)

        coords = batch.coords.cpu().numpy()
        np.save(save_path / "coords.npy", coords)

        num_atoms = np.array(batch.seq_length).astype(np.int16)
        np.save(save_path / "atoms.npy", num_atoms)

        atomics = batch.atomics.cpu().numpy()
        np.save(save_path / "atomics.npy", atomics)

        bonds = batch.bonds.cpu().numpy()
        if bonds.shape[1] != 0:
            np.save(save_path / "bonds.npy", bonds)
