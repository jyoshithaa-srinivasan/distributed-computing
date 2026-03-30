# 🏥 Federated Learning for Privacy-Preserving Healthcare Diagnostics

**CSI3012 Case Study — M.Tech. CSE (Virtusa), VIT**

> Federated Learning In 2026: Privacy-Preserving Distributed Training For Healthcare Diagnostics Across Heterogeneous Nodes.

---

## 📌 Project Overview

This system simulates **5 hospital nodes** collaboratively training a breast cancer classifier **without sharing raw patient data**. Each hospital trains a local neural network on its private data partition and sends only model weights to a central aggregation server.

Built with **Flower (flwr)** federated learning framework + **PyTorch**.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│              Central Aggregation Server          │
│  - FedAvg / FedProx aggregation                 │
│  - Client selection (fraction_fit)              │
│  - Global model redistribution                  │
└──────────────────┬──────────────────────────────┘
                   │  gRPC (Flower RPC)
         ┌─────────┴──────────┐
         │  Model Weights      │   ← Only weights, NO raw data
         └─────────┬──────────┘
    ┌──────────────┼──────────────────────────────┐
    ▼              ▼              ▼                ▼
Node 1          Node 2         Node 3          Node 5
(90% mal)    (70% mal)      (50/50)          (10% mal)
Cancer Spec. Oncology Hosp. General Diag.   Rural Hosp.
```

### Non-IID Data Distribution (Simulating Real Hospitals)

| Node | Hospital Type             | Malignant | Benign |
|------|--------------------------|-----------|--------|
| 1    | Cancer Specialist Clinic  | 90%       | 10%    |
| 2    | Oncology Hospital         | 70%       | 30%    |
| 3    | General Diagnostic Center | 50%       | 50%    |
| 4    | Screening Center          | 30%       | 70%    |
| 5    | Rural General Hospital    | 10%       | 90%    |

---

## 📁 Project Structure

```
federated-healthcare-fl/
├── model.py                    # Neural network (BreastCancerNet)
├── run_experiments.py          # Main runner — all 4 phases
├── requirements.txt
│
├── clients/
│   └── fl_client.py            # Hospital node (Flower NumPyClient)
│
├── server/
│   └── fl_server.py            # Central server + custom aggregation strategy
│
└── utils/
    ├── data_utils.py           # Dataset loading + Non-IID partitioning
    ├── metrics.py              # L2 drift, accuracy, communication overhead
    └── plotting.py             # Charts and result visualization
```

---

## 🚀 How to Run

### 1. Setup Environment

```bash
# Clone / enter the project directory
cd federated-healthcare-fl

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Linux/macOS
# OR
venv\Scripts\activate             # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Run All 4 Experimental Phases

```bash
python run_experiments.py
```

### 3. Run a Specific Phase

```bash
python run_experiments.py --phase 1   # IID vs Non-IID
python run_experiments.py --phase 2   # FedAvg vs FedProx
python run_experiments.py --phase 3   # Dropout resilience
python run_experiments.py --phase 4   # Privacy noise (optional)
```

### 4. Quick Test (fewer rounds)

```bash
python run_experiments.py --rounds 5
```

### Output

All plots are saved to `./results/`:
- `phase1_iid_vs_noniid.png`
- `phase2_fedavg_vs_fedprox_accuracy.png`
- `phase2_client_drift.png`
- `phase3_dropout_resilience.png`
- `phase3_participation_log.png`
- `phase4_privacy_noise.png`

---

## 🧪 Experimental Design

| Phase | Experiment A         | Experiment B              | Variable Changed       | What It Proves                        |
|-------|---------------------|--------------------------|------------------------|---------------------------------------|
| 1     | FedAvg + IID        | FedAvg + Non-IID         | Data distribution      | Heterogeneity degrades FedAvg         |
| 2     | FedAvg + Non-IID    | FedProx + Non-IID        | Aggregation algorithm  | FedProx improves Non-IID convergence  |
| 3     | FedProx fraction=1.0 | FedProx fraction=0.6    | Client participation   | System survives 40% node dropout      |
| 4*    | FedProx + No Noise  | FedProx + Gaussian Noise | Privacy noise          | Accuracy-privacy tradeoff             |

*Phase 4 is optional.

---

## 📊 Distributed System Concepts Demonstrated

| DS Concept          | Implementation                                                    |
|--------------------|-------------------------------------------------------------------|
| Communication       | gRPC message passing via Flower (weights only, no raw data)      |
| Concurrency         | All 5 nodes train locally in parallel each round                  |
| Synchronization     | Server waits for min_fit_clients before aggregation (barrier)     |
| Fault Tolerance     | fraction_fit=0.6 simulates 40% node dropout; system still trains |
| Transparency        | Nodes unaware of others' locations; uniform Flower API access     |
| Consistency         | Eventual consistency — global model redistributed each round      |
| Non-IID Data        | Skewed label ratios across nodes = realistic hospital simulation  |

---

## 📚 Key Technologies

| Component         | Technology              |
|------------------|------------------------|
| FL Framework      | Flower (flwr) v1.7.0   |
| Deep Learning     | PyTorch v2.1.0         |
| Dataset           | Breast Cancer Wisconsin (sklearn) |
| Aggregation       | FedAvg + FedProx       |
| Communication     | gRPC (via Flower)      |
| Visualization     | Matplotlib, Pandas     |

---

## 📈 Expected Results (from literature)

| Condition              | Expected Accuracy | Convergence  | Notes                         |
|-----------------------|------------------|--------------|-------------------------------|
| FedAvg + IID           | ~94%             | ~8 rounds    | Baseline                      |
| FedAvg + Non-IID       | ~78%             | 15+ rounds   | Client drift degrades model   |
| FedProx + Non-IID      | ~91%             | ~10 rounds   | Proximal term reduces drift   |
| FedProx + 60% Dropout  | ~88%             | ~12 rounds   | Fault tolerant                |

---

## 👥 Team

| Roll No.    | Name           |
|-------------|----------------|
| 22MIC0036   | Jyoshithaa J S |
| 22MIC0053   | Shalini G S    |
| 22MID0247   | Likitha        |

**Supervisor:** Dr. A. Sivaranjani, School of Computer Science and Engineering (SCOPE), VIT
