# WaveMamba-Net 🌊🔬

<div align="center">

![WaveMamba-Net Logo](https://img.shields.io/badge/WaveMamba-Net-blue?style=for-the-badge&logo=heartbeat&logoColor=white)

**Dual-Frequency Adaptive Wavelet State-Space Network for Real-Time Pulse Signal Classification**

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-Submitted-orange?style=flat&logo=arxiv)](https://github.com/Laboratory-EverythingAI/WaveMamba-Net)

*Advancing Wearable Health Monitoring with AI-Powered Cardiovascular Analysis*

[**Overview**](#-overview) • [**Features**](#-key-features) • [**Installation**](#-installation) • [**Usage**](#-usage) • [**Datasets**](#-datasets) • [**Results**](#-results) • [**Citation**](#-citation)

</div>

---

## 📋 Overview

**WaveMamba-Net** is a state-of-the-art deep learning framework designed for real-time pulse signal classification in wearable health monitoring devices. By synergistically integrating **wavelet-based multi-scale decomposition** with **efficient state-space modeling**, our model achieves superior performance in cardiovascular pattern recognition under challenging real-world conditions.

### 🎯 Key Achievements

| Dataset | Accuracy | Macro-F1 | Kappa | AUROC | Inference Time |
|---------|----------|----------|-------|-------|----------------|
| **MIMIC-III** | 91.84% | 87.52% | 0.893 | 0.963 | 12ms |
| **PPG-DaLiA** | 88.26% | 86.91% | 0.843 | 0.947 | 12ms |

---

## ✨ Key Features

### 🔹 **Wavelet-Based Signal Decomposition**
- Multi-scale frequency decomposition using Discrete Wavelet Transform (DWT)
- Separates low-frequency baseline trends from high-frequency morphological details
- Energy-oriented high-frequency picking for diagnostic feature enhancement

### 🔹 **Dual-View Architecture**
- **Temporal View**: Captures interperiod variations across cardiac cycles
- **Spatial View**: Extracts intraperiod morphological characteristics
- Adaptive fusion mechanism for complementary information integration

### 🔹 **Efficient State-Space Modeling**
- Mamba blocks with selective state-space mechanisms
- Linear computational complexity O(N) for real-time processing
- Input-dependent dynamic receptive field adjustment

### 🔹 **Multi-Wavelet Condition Convolution**
- Adaptive frequency integration across decomposition levels
- Input-dependent kernel modulation
- Learnable contribution weighting for each frequency band

---

## 🚀 Installation

### Prerequisites
```bash
Python >= 3.8
PyTorch >= 2.0
CUDA >= 12.1 (for GPU acceleration)
```

### Setup
```bash
# Clone the repository
git clone https://github.com/Laboratory-EverythingAI/WaveMamba-Net.git
cd WaveMamba-Net

# Create virtual environment (recommended)
conda create -n wavemamba python=3.10
conda activate wavemamba

# Install dependencies
pip install -r requirements.txt
```

### Required Packages
```bash
torch>=2.0.0
numpy>=1.24.0
scipy>=1.10.0
pywavelets>=1.4.1
scikit-learn>=1.3.0
matplotlib>=3.7.0
pandas>=2.0.0
wfdb>=4.1.0
```

---

## 📊 Datasets

### MIMIC-III Waveform Database
- **Source**: https://physionet.org/content/mimic3wdb-matched/1.0/
- **Description**: ICU patient PPG signals with cardiovascular conditions
- **Size**: 10,282 patients, 245,680 signal segments
- **Task**: 5-class arrhythmia classification
- **Access**: Free with PhysioNet credentialed account

### PPG-DaLiA Dataset
- **Source**: https://archive.ics.uci.edu/dataset/495/ppg+dalia
- **Description**: Daily activity PPG signals from healthy subjects
- **Size**: 15 subjects, 30 hours of recordings
- **Task**: 4-class stress level assessment
- **Access**: Publicly available without registration

### Sample Data
Example MIMIC-III waveform files are included in the repository:
```
3000781.hea          # Header file
3000781_0001.dat     # Waveform data segment 1
3000781_0001.hea     # Segment 1 header
...
```

---

## 💻 Usage

### Quick Start

#### 1️⃣ **Single-Lead Signal Processing**
```bash
python single_lead.py --data_path ./data/mimic3 --model_config config.py
```

#### 2️⃣ **Multi-Lead Signal Processing**
```bash
python multi_leads.py --data_path ./data/mimic3 --leads II,V5 --batch_size 32
```

#### 3️⃣ **Feature Extraction**
```bash
python extract_features.py --input_file 3000781_0001.dat --output_dir ./features
```

#### 4️⃣ **Training from Scratch**
```bash
python train.py --dataset mimic3 --epochs 100 --lr 1e-3 --gpu 0
```

#### 5️⃣ **Hybrid Model Training**
```bash
python hybrid.py --temporal_model mamba --spatial_model mamba --fusion gated
```

### Configuration

Edit `config.py` to customize model parameters:

```python
# Model Architecture
EMBEDDING_DIM = 256
NUM_MAMBA_BLOCKS = 6
DROPOUT_PROB = 0.3

# Wavelet Configuration
WAVELET_TYPE = 'db4'
DECOMPOSITION_LEVELS = 3

# Training Configuration
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
```

### Combining Processed Data
```bash
python combine.py --input_dir ./processed --output_file combined_dataset.npz
```

---

## 📈 Results

### Performance Comparison

<div align="center">

| Method | MIMIC-III Acc (%) | MIMIC-III Macro-F1 (%) | PPG-DaLiA Acc (%) | PPG-DaLiA Macro-F1 (%) |
|--------|-------------------|------------------------|-------------------|------------------------|
| SVM | 72.35±0.83 | 58.42±1.26 | 68.12±1.45 | 62.38±1.82 |
| LSTM | 83.47±0.58 | 75.63±0.94 | 78.95±0.98 | 75.84±1.21 |
| Transformer | 85.63±0.61 | 78.94±0.92 | 81.27±0.95 | 78.85±1.18 |
| MLSTM-FCN | 88.15±0.46 | 83.26±0.72 | 84.73±0.71 | 82.68±0.89 |
| **WaveMamba-Net** | **91.84±0.39** | **87.52±0.64** | **88.26±0.58** | **86.91±0.76** |

</div>

### Ablation Study Highlights

| Component Removed | Accuracy Drop (MIMIC-III) |
|-------------------|---------------------------|
| Wavelet Decomposition | -4.61% |
| Mamba Blocks | -6.13% |
| Dual-View Fusion | -3.28% |
| Energy-Oriented Picking | -2.68% |

---

## 🏗️ Architecture

```
Input Signal (Raw PPG)
    ↓
[Wavelet Decomposition] → Low-Freq + High-Freq Components
    ↓
[Energy-Oriented Picking] → Enhanced Diagnostic Features
    ↓                    ↓
[Temporal Learner]   [Spatial Learner]
(WTSEM + Mamba)      (WSSEM + Mamba)
    ↓                    ↓
[Multi-Wavelet Condition Convolution]
    ↓
[Dual-View Fusion] → Gated Hadamard Product
    ↓
[Classification Head] → Patient Status Prediction
```

---

## 📝 Project Structure

```
WaveMamba-Net/
├── config.py              # Configuration parameters
├── networks.py            # Model architecture definitions
├── train.py              # Training script
├── single_lead.py        # Single-lead processing
├── multi_leads.py        # Multi-lead processing
├── hybrid.py             # Hybrid model implementation
├── extract_features.py   # Feature extraction utilities
├── combine.py            # Data combination script
├── utils.py              # Helper functions
├── requirements.txt      # Python dependencies
├── data/                 # Dataset directory
│   ├── mimic3/          # MIMIC-III data
│   └── ppg_dalia/       # PPG-DaLiA data
└── checkpoints/          # Saved model weights
```

---




## 🙏 Acknowledgments

We thank the PhysioNet and UCI Machine Learning Repository for providing public datasets.

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Laboratory-EverythingAI/WaveMamba-Net&type=Date)](https://star-history.com/#Laboratory-EverythingAI/WaveMamba-Net&Date)

---

<div align="center">

**Made with ❤️ by Laboratory-EverythingAI**

*Advancing AI for Healthcare Innovation*

[![GitHub](https://img.shields.io/badge/GitHub-Laboratory--EverythingAI-181717?style=flat&logo=github)](https://github.com/Laboratory-EverythingAI)

</div>
