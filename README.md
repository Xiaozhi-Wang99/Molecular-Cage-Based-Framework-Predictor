<div align="center">
  <img src="./Figure/LOGO.jpg" alt="Molecular-Cage-Based Framework Predictor logo" width="180"/>

  # Molecular-Cage-Based-Framework-Predictor
  ### An AI-assisted Interactive Paradigm to Accelerate the Targeted Discovery of High-Performance Porous Coordination Cages

  [![Python](https://img.shields.io/badge/Python-3.12.7-blue.svg)](https://www.python.org/)
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-ee4c2c.svg)](https://pytorch.org/)
  [![PyG](https://img.shields.io/badge/PyG-2.7.0-green.svg)](https://pyg.org/)
  [![RDKit](https://img.shields.io/badge/RDKit-2025.3.6-blueviolet.svg)](https://www.rdkit.org/)
</div>

---

## 📖 About

Two challenges complicate the targeted synthesis of **porous coordination cages (PCCs)**. It is difficult to predict which ligands and metal ions will form a stable cage and whether those cages will assemble into an **ordered framework** that extends porosity beyond individual cavities.

Our **AI-assisted screening workflow** combines molecular graphs, ligand fingerprints, and metal descriptors. **PCCGCN-1** predicts whether a candidate combination can form a stable cage. For candidates that pass this first stage, **PCCGCN-2** predicts framework formation.

Use the graphical interface to explore one candidate at a time, or run the command-line tools to screen a CSV file and compare PCCGCN with four baseline models on the supplied test sets.

---

## 🏗️ Framework Overview

<div align="center">
  <img src="./Figure/Figure%201.jpg" alt="Two-stage screening workflow, PCCGCN-1 architecture, t-SNE projections, and model accuracy comparisons" width="850"/>
  <p><i>Figure 1. Screening for cage and framework formation, the architecture of PCCGCN-1, and comparison with four baseline models.</i></p>
</div>

---

## 🖥️ Graphical User Interface (GUI)

Enter SMILES strings for **Ligand A**, **Ligand B**, and **Ligand V**, then select a **Metal**. Check the structures displayed beneath the inputs and click **Run Analysis**. The **Cage** and **Framework** panels show the two predictions.

<div align="center">
  <img src="./Figure/GUI.png" alt="The predictor showing three ligand structures, cobalt, and positive predictions for both cage and framework formation" width="850"/>
  <p><i>Figure 2. The Molecular-Cage-Based Framework Predictor displays the input structures and the predicted outcome for each stage.</i></p>
</div>

---

## 📦 Requirements

We tested the example below with Python 3.12.7 and the package versions listed in [requirements.txt](./requirements.txt).

| Package | Recommended Version | Description |
| :--- | :---: | :--- |
| **Python** | 3.12.7 | Runtime environment |
| **PyTorch** | 2.10.0 | Neural network inference |
| **PyTorch Geometric (PyG)** | 2.7.0 | Graph convolutions and pooling |
| **RDKit** | 2025.3.6 | SMILES parsing, molecular fingerprints, and structure drawing |
| **NumPy** | 1.26.4 | Feature arrays and numerical operations |
| **pandas** | 2.2.3 | CSV input and prediction tables |
| **SciPy** | 1.17.1 | Scientific computing |
| **scikit-learn** | 1.5.2 | Baseline classifiers, feature scaling, and outlier detection |
| **joblib** | 1.4.2 | Loading saved models and scalers |
| **PyQt5** | 5.15.11 | Graphical user interface |

---

## 🛠 Installation

```bash
# 1. Clone the repository
git clone https://github.com/Xiaozhi-Wang99/Molecular-Cage-Based-Framework-Predictor.git
cd Molecular-Cage-Based-Framework-Predictor

# 2. Create and activate a Conda environment
conda create -n pccgcn python=3.12.7 -y
conda activate pccgcn

# 3. Install the dependencies
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. PCCGCN and the deep neural network (DNN) use CUDA when available and otherwise run on the CPU.

---

## 🚀 Quick Start

### 1. Try the graphical interface

```bash
python main_gui.py
```

Keep the prefilled ligands and cobalt (`Co`), then click **Run Analysis**. The expected predictions are **Cage = Yes** and **Framework = Yes**.

### 2. Screen your own candidates

Save one candidate per row in `candidates.csv`. Use the exact column names `LA,LB,V,M`. The first three columns contain SMILES strings for Ligands A, B, and V. The last column contains a metal symbol.

**Supported metals** include `Co`, `Zn`, `Ni`, `Fe`, `Mn`, `Mg`, `Cr`, `Zr`, `Ce`, `Cu`, `K`, and `Ag`.

<details>
<summary>Copy the default GUI example into candidates.csv</summary>

```csv
LA,LB,V,M
O=C(C1=CC(C(O)=O)=CC(NCC2=CC=CC=C2)=C1)O,O=C(C1=CC(C(O)=O)=CC(NCC2=CC=CC=C2)=C1)O,OC1=C(S(C2=CC(C(C)(C)C)=CC(S(C3=C(O)C(S(=O)4=O)=CC(C(C)(C)C)=C3)(=O)=O)=C2O)(=O)=O)C=C(C(C)(C)C)C=C1S(C5=CC(C(C)(C)C)=CC4=C5O)(=O)=O,Co
```

</details>

```bash
python main_pccgcn.py --input candidates.csv
```

Open `results/custom/pccgcn/` to inspect the output.

| File | What to look for |
| :--- | :--- |
| `PCCGCN_1.csv` | `pred_label1` reports the cage prediction. |
| `PCCGCN_2.csv` | `pred_label2` reports the framework prediction. |
| `summary.csv` | Sample count and elapsed time for each task. |

Check the `status` column before interpreting each prediction.

| Status | Interpretation |
| :--- | :--- |
| `ok` | The model predicted `1` (**Yes**) or `0` (**No**). |
| `invalid_smiles`, `unsupported_metal`, or `out_of_domain` | The prediction is blank. Check the SMILES, the metal symbol, or whether the ligands fall within the model's applicability domain. |
| `no_cage` | The cage prediction was negative, so the program assigns `0` for framework formation. |

### 3. Evaluate the pretrained models

Run without `--input` to evaluate each task on its own test set. Each set contains 20,000 samples, with 10,000 examples per class.

```bash
# Evaluate PCCGCN-1 and PCCGCN-2
python main_pccgcn.py

# Evaluate PLS-DA, random forest, DNN, and k-nearest neighbors
python main_baseline.py
```

The scripts save predictions and a `summary.csv` with accuracy and elapsed time in `results/test/pccgcn/` and `results/test/baseline/`, respectively.

KNN requires several gigabytes of memory. To run the other three baselines separately, use `python main_baseline.py --models PLSDA RF DNN`.

## 📁 Repository Structure

```text
Molecular-Cage-Based-Framework-Predictor2/
├── Figure/
│   ├── LOGO.jpg                       # Project logo
│   ├── Figure 1.jpg                   # Framework overview and model comparisons
│   └── GUI.png                        # Interface screenshot
├── data/
│   ├── elemental_descriptors.csv      # Metal descriptors
│   ├── Model1/                        # Cage formation test set
│   │   ├── X_test.csv
│   │   └── y_test.csv
│   └── Model2/                        # Framework formation test set
│       ├── X_test.csv
│       └── y_test.csv
├── model/
│   ├── Ligand_L_lof_model.joblib      # Outlier detector for Ligands A and B
│   ├── Ligand_V_lof_model.joblib      # Outlier detector for Ligand V
│   ├── Model1/                        # Cage classifiers and feature scalers
│   └── Model2/                        # Framework classifiers and feature scalers
├── skill/
│   └── molecular-cage-classifier.zip  # Rule-based classification guide
├── main_gui.py                        # Launch the graphical interface
├── main_pccgcn.py                     # Run PCCGCN predictions and evaluation
├── main_baseline.py                   # Run the four baseline classifiers
├── utils_gui.py                       # Single-candidate inference
├── utils_pccgcn.py                    # Molecular graphs and PCCGCN architectures
├── utils_baseline.py                  # Baselines, input checks, and evaluation
├── requirements.txt                   # Pinned package versions
└── README.md
```

## ✍️ Citation

If you use these models or datasets in your research, please cite the associated manuscript and the [repository](https://github.com/Xiaozhi-Wang99/Molecular-Cage-Based-Framework-Predictor). Include the commit identifier to specify the version you used.

## ✉️ Contact

For questions about the models or datasets, please contact the author.

```text
Author: Xiao-Zhi Wang
E-mail: wangxiaozhi@hnu.edu.cn
Affiliation: Hunan University
```
