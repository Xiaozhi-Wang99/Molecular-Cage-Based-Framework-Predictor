from types import SimpleNamespace

import joblib
import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_add_pool as gsp


def one_hot_encoding_unk(value, known_list):
    encoding = [0] * (len(known_list) + 1)
    index = known_list.index(value) if value in known_list else -1
    encoding[index] = 1
    return encoding


class featurization_parameters:
    def __init__(self):
        self.max_atomic_num = 100
        self.atom_features = {
            "atomic_num": list(range(self.max_atomic_num)),
            "total_degree": [0, 1, 2, 3, 4, 5],
            "formal_charge": [-3, -2, -1, 0, 1, 2, 3],
            "total_numHs": [0, 1, 2, 3, 4],
            "hybridization": [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
            ],
        }
        self.atom_fdim = (
            sum((len(known_list) + 1 for known_list in self.atom_features.values())) + 3
        )


feature_params = featurization_parameters()


def atom_features(atom: Chem.rdchem.Atom):
    if atom is None:
        atom_feature_vector = [0] * feature_params.atom_fdim
    else:
        atom_feature_vector = (
            one_hot_encoding_unk(
                atom.GetAtomicNum() - 1, feature_params.atom_features["atomic_num"]
            )
            + one_hot_encoding_unk(
                atom.GetTotalDegree(), feature_params.atom_features["total_degree"]
            )
            + one_hot_encoding_unk(
                atom.GetFormalCharge(), feature_params.atom_features["formal_charge"]
            )
            + one_hot_encoding_unk(
                int(atom.GetTotalNumHs()), feature_params.atom_features["total_numHs"]
            )
            + one_hot_encoding_unk(
                int(atom.GetHybridization()), feature_params.atom_features["hybridization"]
            )
            + [1 if atom.IsInRing() else 0]
            + [1 if atom.GetIsAromatic() else 0]
            + [atom.GetMass() * 0.01]
        )
    return atom_feature_vector


class CageGCNModel1(torch.nn.Module):
    def __init__(self, dropout=0.3):
        super(CageGCNModel1, self).__init__()
        self.in_channels = 131
        self.out_channels = 64
        self.conv1 = GCNConv(self.in_channels, 64)
        self.conv2 = GCNConv(64, 64)
        self.conv3 = GCNConv(64, self.out_channels)
        self.cnn1 = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=8, kernel_size=5, stride=1),
            nn.MaxPool1d(kernel_size=2),
        )
        self.cnn2 = nn.Sequential(
            nn.Conv1d(in_channels=8, out_channels=16, kernel_size=5, stride=1),
            nn.MaxPool1d(kernel_size=2),
        )
        self.cnn3 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, stride=1),
            nn.MaxPool1d(kernel_size=2),
        )
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(self.out_channels * 3 + 252 * 32 + 6, 1024)
        self.linear2 = nn.Linear(1024, 128)
        self.linear3 = nn.Linear(128, 32)
        self.linear4 = nn.Linear(32, 2)

    def forward(self, smiles_data, cnn_features, M):
        all_gcn_outputs = []
        for mol_data in smiles_data:
            x1, edge_index = (mol_data.x, mol_data.edge_index)
            x1 = F.relu(self.conv1(x1.float(), edge_index))
            x1 = F.relu(self.conv2(x1.float(), edge_index))
            x1 = self.conv3(x1, edge_index)
            x1 = gsp(x1, mol_data.batch)
            all_gcn_outputs.append(x1)
        gcn_output = torch.cat(all_gcn_outputs, dim=1)
        x2 = F.relu(self.cnn1(cnn_features))
        x2 = F.relu(self.cnn2(x2))
        x2 = self.cnn3(x2)
        cnn_output = x2.view(x2.size(0), -1)
        x = torch.cat([gcn_output, cnn_output, M], dim=1)
        x = F.relu(self.linear1(x.float()))
        x = self.dropout(x)
        x = F.relu(self.linear2(x))
        x = self.dropout(x)
        features = self.linear3(x)
        x = F.relu(features)
        x = self.dropout(x)
        x = self.linear4(x)
        return (x, features)


class CageGCNModel2(torch.nn.Module):
    def __init__(self, dropout=0.3):
        super(CageGCNModel2, self).__init__()
        self.in_channels = 131
        self.out_channels = 256
        self.conv1 = GCNConv(self.in_channels, 256)
        self.conv2 = GCNConv(256, 256)
        self.conv3 = GCNConv(256, self.out_channels)
        self.cnn1 = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=16, kernel_size=5, stride=1),
            nn.MaxPool1d(kernel_size=5),
        )
        self.cnn2 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, stride=1),
            nn.MaxPool1d(kernel_size=5),
        )
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(self.out_channels * 3 + 80 * 32 + 6, 1024)
        self.linear2 = nn.Linear(1024, 256)
        self.linear3 = nn.Linear(256, 32)
        self.linear4 = nn.Linear(32, 2)

    def forward(self, smiles_data, cnn_features, M):
        all_gcn_outputs = []
        for mol_data in smiles_data:
            x1, edge_index = (mol_data.x, mol_data.edge_index)
            x1 = F.relu(self.conv1(x1.float(), edge_index))
            x1 = F.relu(self.conv2(x1.float(), edge_index))
            x1 = self.conv3(x1, edge_index)
            x1 = gsp(x1, mol_data.batch)
            all_gcn_outputs.append(x1)
        gcn_output = torch.cat(all_gcn_outputs, dim=1)
        x2 = F.relu(self.cnn1(cnn_features))
        x2 = self.cnn2(x2)
        cnn_output = x2.view(x2.size(0), -1)
        x = torch.cat([gcn_output, cnn_output, M], dim=1)
        x = F.relu(self.linear1(x.float()))
        x = self.dropout(x)
        x = F.relu(self.linear2(x))
        x = self.dropout(x)
        features = self.linear3(x)
        x = F.relu(features)
        x = self.dropout(x)
        x = self.linear4(x)
        return (x, features)


def molecule(mol):
    x = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    pairs = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    edge = (
        np.array([e for pair in pairs for e in (pair, pair[::-1])], dtype=np.int64).reshape(-1, 2).T
    )
    return (x, edge)


def batch_graph(items, device):
    xs, edges = zip(*items)
    counts = np.array(list(map(len, xs)))
    offsets = counts.cumsum() - counts
    edge = np.concatenate(edges, axis=1) + np.repeat(offsets, [a.shape[1] for a in edges])
    batch = np.repeat(np.arange(len(items), dtype=np.int64), counts)
    return SimpleNamespace(
        x=torch.from_numpy(np.concatenate(xs)).to(device),
        edge_index=torch.from_numpy(edge).to(device),
        batch=torch.from_numpy(batch).to(device),
    )


def load_pccgcn(folder, task, name, device):
    model = (CageGCNModel1 if task == 1 else CageGCNModel2)()
    model.load_state_dict(torch.load(folder / "PCCGCN.pt", map_location="cpu", weights_only=True))
    scalers = [joblib.load(folder / f"standard_scaler_{k}.joblib") for k in ("lA", "lB", "v")]
    return (model.to(device).eval(), scalers)


def pccgcn(bundle, text, mol, fp, metal, device):
    model, scalers = bundle
    cols = ["LA", "LB", "V"]
    graphs = {s: molecule(mol[s]) for k in cols for s in text[k].unique()}
    output = []
    for j in range(0, len(text), 128):
        part = text.iloc[j : j + 128]
        batches, channels = ([], [])
        for k, scaler in zip(cols, scalers):
            batches.append(batch_graph([graphs[s] for s in part[k]], device))
            channels.append(scaler.transform(np.stack([fp[s] for s in part[k]])))
        inputs = torch.as_tensor(np.stack(channels, axis=1), dtype=torch.float32, device=device)
        metals = torch.as_tensor(metal[j : j + 128], device=device)
        logits, _ = model(batches, inputs, metals)
        output.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(output)
