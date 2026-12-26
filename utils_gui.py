import csv
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_add_pool as gsp
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from joblib import load
import os


def one_hot_encoding_unk(value, known_list):
    encoding = [0] * (len(known_list) + 1)
    index = known_list.index(value) if value in known_list else -1
    encoding[index] = 1
    return encoding


class featurization_parameters:
    def __init__(self):
        self.max_atomic_num = 100
        self.atom_features = {'atomic_num': list(range(self.max_atomic_num)),
                              'total_degree': [0, 1, 2, 3, 4, 5],
                              'formal_charge': [-3, -2, -1, 0, 1, 2, 3],
                              'total_numHs': [0, 1, 2, 3, 4],
                              'hybridization': [Chem.rdchem.HybridizationType.SP,
                                                Chem.rdchem.HybridizationType.SP2,
                                                Chem.rdchem.HybridizationType.SP3,
                                                Chem.rdchem.HybridizationType.SP3D,
                                                Chem.rdchem.HybridizationType.SP3D2]}

        self.atom_fdim = sum(len(known_list) + 1 for known_list in self.atom_features.values()) + 3
        self.bond_fdim = 6


feature_params = featurization_parameters()


def atom_features(atom: Chem.rdchem.Atom):
    if atom is None:
        atom_feature_vector  = [0] * feature_params.atom_fdim
    else:
        atom_feature_vector  = one_hot_encoding_unk(atom.GetAtomicNum() - 1, feature_params.atom_features['atomic_num']) + \
            one_hot_encoding_unk(atom.GetTotalDegree(), feature_params.atom_features['total_degree']) + \
            one_hot_encoding_unk(atom.GetFormalCharge(), feature_params.atom_features['formal_charge']) + \
            one_hot_encoding_unk(int(atom.GetTotalNumHs()), feature_params.atom_features['total_numHs']) + \
            one_hot_encoding_unk(int(atom.GetHybridization()), feature_params.atom_features['hybridization']) + \
            [1 if atom.IsInRing()else 0] + \
            [1 if atom.GetIsAromatic() else 0] + \
            [atom.GetMass() * 0.01]
    return atom_feature_vector


def bond_features(bond: Chem.rdchem.Bond):
    if bond is None:
        bond_feature_vector = [0] * feature_params.bond_fdim
    else:
        bt = bond.GetBondType()
        bond_feature_vector = [
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            (bond.GetIsConjugated() if bt is not None else 0),
            (bond.IsInRing() if bt is not None else 0)
        ]
    return bond_feature_vector


def calc_ecfp(mols, radius=3, bit_len=2048):
    fps = np.zeros((len(mols), bit_len))
    for i, mol in enumerate(mols):
        try:
            Morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bit_len)
            fp = Morgan_gen.GetFingerprint(mol)
            DataStructs.ConvertToNumpyArray(fp, fps[i, :])
        except:
            pass
    return pd.DataFrame(fps)


def csv_to_dict(file_path):
    with open(file_path, 'r') as csv_file:
        csv_reader = csv.DictReader(csv_file)
        data = {}
        for row in csv_reader:
            key = row['Symbol']
            values = [row[column] for column in csv_reader.fieldnames if column != 'Symbol']
            data[key] = values
        return data


def metal_matching(metal_column, elemental_dict):
    new_df = pd.DataFrame(columns=['M1', 'M2', 'M3', 'M4', 'M5', 'M6'])
    for element in metal_column:
        if element in elemental_dict:
            data_values = elemental_dict[element]
            new_row = pd.DataFrame({'M1': [data_values[0]],
                                    'M2': [data_values[1]],
                                    'M3': [data_values[2]],
                                    'M4': [data_values[3]],
                                    'M5': [data_values[4]],
                                    'M6': [data_values[5]]})
            new_df = pd.concat([new_df, new_row], ignore_index=True)
        else:
            new_row = pd.DataFrame({'M1': [None],
                                    'M2': [None],
                                    'M3': [None],
                                    'M4': [None],
                                    'M5': [None],
                                    'M6': [None]})
            new_df = pd.concat([new_df, new_row], ignore_index=True)
    return new_df


def process_smiles(data_row, smiles_columns):
    all_smiles_data = []

    for column_name in smiles_columns:
        smiles = data_row[f'{column_name}']
        mol = Chem.MolFromSmiles(smiles)

        xs = []
        for atom in mol.GetAtoms():
            x = atom_features(atom)
            xs.append(x)
        x = torch.tensor(xs)

        edge_indices, edge_attrs = [], []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            e = bond_features(bond)
            edge_indices += [[i, j], [j, i]]
            edge_attrs += [e, e]

        edge_index = torch.tensor(edge_indices)
        edge_index = edge_index.t().to(torch.long).view(2, -1)
        edge_attr = torch.tensor(edge_attrs).view(-1, 6)

        all_smiles_data.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles))

    m_values = data_row[["M1", "M2", "M3", "M4", "M5", "M6"]].values
    if m_values.dtype == object:
        m_values = m_values.astype(float)
    M = torch.tensor(m_values, dtype=torch.float)

    return all_smiles_data, M


def smiles_data_process(dataset, smiles_columns, model_pred_path):
    dataset = dataset.reset_index(drop=True)
    processed_data = []
    cnn_features = cnn_features_gen(dataset[['L1', 'L2', 'V']], model_pred_path)

    for index, row in dataset.iterrows():
        smiles_data, M = process_smiles(row, smiles_columns)
        processed_data.append((smiles_data, cnn_features[index], M))
    return processed_data


def cnn_features_gen(data, model_pred_path):
    data_l1 = calc_ecfp([Chem.MolFromSmiles(smiles) for smiles in data['L1'].values])
    data_l2 = calc_ecfp([Chem.MolFromSmiles(smiles) for smiles in data['L2'].values])
    data_v = calc_ecfp([Chem.MolFromSmiles(smiles) for smiles in data['V'].values])

    scaler_l1 = load(model_pred_path + 'standard_scaler_lA.joblib')
    scaler_l2 = load(model_pred_path + 'standard_scaler_lB.joblib')
    scaler_v = load(model_pred_path + 'standard_scaler_v.joblib')

    l1_scaled = scaler_l1.transform(data_l1)
    l2_scaled = scaler_l2.transform(data_l2)
    v_scaled = scaler_v.transform(data_v)

    features_tensor = torch.stack([torch.tensor(l1_scaled, dtype=torch.float),
                            torch.tensor(l2_scaled, dtype=torch.float),
                            torch.tensor(v_scaled, dtype=torch.float)], dim=1)

    return features_tensor


class PCCGCN1(torch.nn.Module):
    def __init__(self, dropout=0.3):
        super(PCCGCN1, self).__init__()
        self.in_channels = 131
        self.out_channels = 64
        self.conv1 = GCNConv(self.in_channels, 64)
        self.conv2 = GCNConv(64, 64)
        self.conv3 = GCNConv(64, self.out_channels)

        self.cnn1 = nn.Sequential(nn.Conv1d(in_channels=3, out_channels=8, kernel_size=5, stride=1),
                                   nn.MaxPool1d(kernel_size=2)) #2048->[2048-5+1]=2044->2044/2=1022
        self.cnn2 = nn.Sequential(nn.Conv1d(in_channels=8, out_channels=16, kernel_size=5, stride=1),
                                   nn.MaxPool1d(kernel_size=2))#1022->[1022-5+1]=1018->1018/2=509
        self.cnn3 = nn.Sequential(nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, stride=1),
                                  nn.MaxPool1d(kernel_size=2))#509->[509-5+1]=505->505/2=252.5=252

        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(self.out_channels * 3 + 252*32 + 6, 1024)
        self.linear2 = nn.Linear(1024, 128)
        self.linear3 = nn.Linear(128, 32)
        self.linear4 = nn.Linear(32, 2)

    def forward(self, smiles_data, cnn_features, M):
        all_gcn_outputs = []
        for mol_data in smiles_data:
            x1, edge_index = mol_data.x, mol_data.edge_index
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
        x = F.relu(self.linear3(x))
        x = self.dropout(x)
        x = self.linear4(x)
        return x


class PCCGCN2(torch.nn.Module):
    def __init__(self, dropout=0.3):
        super(PCCGCN2, self).__init__()
        self.in_channels = 131
        self.out_channels = 256
        self.conv1 = GCNConv(self.in_channels, 256)
        self.conv2 = GCNConv(256, 256)
        self.conv3 = GCNConv(256, self.out_channels)

        self.cnn1 = nn.Sequential(nn.Conv1d(in_channels=3, out_channels=16, kernel_size=5, stride=1),
                                  nn.MaxPool1d(kernel_size=5))  # 2048->[2048-5+1]=2044->2044/5=408.8=408
        self.cnn2 = nn.Sequential(nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, stride=1),
                                  nn.MaxPool1d(kernel_size=5))  # 408->[408-5+1]=404->404/5=80.96=80

        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(self.out_channels * 3 + 80*32 + 6, 1024)
        self.linear2 = nn.Linear(1024, 256)
        self.linear3 = nn.Linear(256, 32)
        self.linear4 = nn.Linear(32, 2)

    def forward(self, smiles_data, cnn_features, M):
        all_gcn_outputs = []
        for mol_data in smiles_data:
            x1, edge_index = mol_data.x, mol_data.edge_index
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
        x = F.relu(self.linear3(x))
        x = self.dropout(x)
        x = self.linear4(x)
        return x


class GCNDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        smiles_data, cnn_features, M = self.data[idx]
        return smiles_data, cnn_features, M


def gui_predict_single(lA_smiles, lB_smiles, v_smiles, metal_symbol, elemental_dict, model_dir, DEVICE):
    input_df = pd.DataFrame({
        'L1': [lA_smiles],
        'L2': [lB_smiles],
        'V': [v_smiles],
        'M': [metal_symbol]
    })

    data_m = metal_matching(input_df['M'], elemental_dict)
    data_pre = pd.concat([input_df, data_m], axis=1)
    smiles_columns = ['L1', 'L2', 'V']

    pre_data_1 = smiles_data_process(data_pre, smiles_columns, model_dir + 'Model1/')
    loader_1 = DataLoader(GCNDataset(pre_data_1), batch_size=1, shuffle=False)
    model1 = PCCGCN1().to(DEVICE)
    model1.load_state_dict(torch.load(model_dir + 'Model1/PCCGCN.pt', map_location=DEVICE))

    model1.eval()
    pred1 = []
    with torch.no_grad():
        for smiles_data, cnn_features, M in loader_1:
            smiles_data = [data.to(DEVICE) for data in smiles_data]
            cnn_features = cnn_features.to(DEVICE)
            M = M.to(DEVICE)

            out1 = model1(smiles_data, cnn_features, M)
            out_probs1 = F.softmax(out1, dim=1)
            pred1 = out_probs1.argmax(dim=1)

    if pred1 == 0:
        return 0, 0

    pre_data_2 = smiles_data_process(data_pre, smiles_columns, model_dir + 'Model2/')
    loader_2 = DataLoader(GCNDataset(pre_data_2), batch_size=1, shuffle=False)
    model2 = PCCGCN2().to(DEVICE)
    model2.load_state_dict(torch.load(model_dir + 'Model2/PCCGCN.pt', map_location=DEVICE))

    model2.eval()
    pred2 = []
    with torch.no_grad():
        for smiles_data, cnn_features, M in loader_2:
            smiles_data = [data.to(DEVICE) for data in smiles_data]
            cnn_features = cnn_features.to(DEVICE)
            M = M.to(DEVICE)

            out2 = model2(smiles_data, cnn_features, M)
            out_probs2 = F.softmax(out2, dim=1)
            pred2 = out_probs2.argmax(dim=1)
    return pred1, pred2