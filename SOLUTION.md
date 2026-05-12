# Solution for SMILES-2026 Hallucination Detection

## 1. Reproduction Instructions

### 1.1 Environment Setup

Execute the following commands from the project root directory:

pip install -r requirements.txt

### 1.2 Execution

python solution.py

### 1.3 Expected Output

After successful execution, the following files are created:

- results.json – contains evaluation metrics averaged across folds
- predictions.csv – contains predictions for the competition test set

The primary metric is avg_test_auroc in results.json.

Note: The first run downloads the Qwen2.5-0.5B model (approximately 1 GB). Runtime is approximately 5–10 minutes on CPU.

---

## 2. Modified Files

Three files were modified as permitted by the competition rules:

| File | Purpose |
|------|---------|
| splitting.py | Data split strategy (train / validation / test) |
| aggregation.py | Feature extraction from hidden states |
| probe.py | Classifier architecture and training logic |

All other files (model.py, evaluate.py, solution.py) remain unchanged.

---

## 3. Splitting Strategy (splitting.py)

### 3.1 Original Implementation

A single stratified random split into train / validation / test sets.

### 3.2 Implemented Solution

Stratified 5-fold cross-validation with a fixed hold-out test set.

Parameters:

| Parameter | Value |
|-----------|-------|
| Test set size | 15% of total data |
| Number of folds | 5 |
| Stratification | Enabled (preserves class ratio) |
| Random seed | 42 |

Rationale:

- The dataset contains only 689 labelled samples. A single split may produce statistically unstable performance estimates.
- K-fold cross-validation provides a more robust average across multiple validation sets.
- A fixed test set (15%) ensures that the final evaluation is performed on unseen data.

---

## 4. Feature Extraction (aggregation.py)

### 4.1 Original Implementation

The baseline extraction selected only the last token of the final transformer layer, producing a feature vector of size 896.

### 4.2 Implemented Solution

The extraction pipeline now produces three feature groups from the final transformer layer, concatenated into a single vector:

| Feature Group | Operation | Output Dimension |
|---------------|-----------|------------------|
| Mean pooling | Average across all real tokens | 896 |
| Standard deviation | Per-dimension standard deviation across tokens | 896 |
| First-last difference | Last token vector minus first token vector | 896 |

Total feature dimension: 2688

### 4.3 Rationale

- Mean pooling captures the overall semantic content of the entire response.
- Standard deviation serves as a proxy for uncertainty or variability in token-wise representations. Hallucinated responses may exhibit different variance patterns.
- First-last difference measures representation drift during generation. Hallucinations may manifest as unnatural changes from the start to the end of the response.

### 4.4 Geometric Features

Geometric features (layer norms, cosine similarity between early and late layers) were implemented but disabled in the final solution (USE_GEOMETRIC = False). Experimental results showed inconsistent improvement across folds (fluctuations of +-0.5% AUROC), so they were excluded.

---

## 5. Classifier Architecture (probe.py)

### 5.1 Original Implementation

Single hidden layer:

Linear(256) -> ReLU -> Linear(1)

Training was performed for 200 epochs with Adam optimizer, no regularization, no early stopping.

### 5.2 Implemented Architecture

Multi-layer perceptron with batch normalization and dropout:

Linear(512) -> BatchNorm1d(512) -> ReLU -> Dropout(0.3)
Linear(256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.3)
Linear(1)

### 5.3 Training Configuration

| Component | Setting |
|-----------|---------|
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Loss function | BCEWithLogitsLoss with class weighting |
| Max epochs | 150 |
| Early stopping patience | 15 epochs |
| Learning rate scheduler | ReduceLROnPlateau (factor 0.5, patience 10) |
| Validation split | 20% of training data |
| Dropout rate | 0.3 |

### 5.4 Decision Threshold Tuning

fit_hyperparameters() performs a grid search over 81 thresholds between 0.1 and 0.9 to maximise F1 score on the validation set. The default threshold (0.5) is also evaluated.

### 5.5 Rationale

- Batch Normalisation stabilises training and handles varying feature scales.
- Dropout reduces overfitting given the limited dataset size (689 samples).
- AdamW provides better regularisation than standard Adam.
- Early stopping prevents unnecessary training and mitigates overfitting.
- Threshold tuning is specifically optimised for F1, which is the secondary reported metric.

---

## 6. Experimental Results and Ablation Study

### 6.1 Successful Modifications

| Modification | Observed Improvement | Included in Final |
|--------------|----------------------|-------------------|
| Mean pooling vs. last token | +3-4% AUROC | Yes |
| Adding standard deviation feature | +1-2% AUROC | Yes |
| Adding first-last difference | +1% AUROC | Yes |
| BatchNorm layers | Faster convergence, +1% | Yes |
| Dropout (0.3) | Reduced overfitting | Yes |
| 5-fold cross-validation | +2% stability | Yes |
| Early stopping | Reduced overfitting | Yes |

### 6.2 Attempts Excluded from Final Solution

| Experiment | Result | Reason for Exclusion |
|------------|--------|----------------------|
| Multiple layer concatenation (layers 20, 22, 24) | Negligible improvement (<0.1%) | Increased feature dimension from 2688 to 8064 without significant gain |
| Max pooling | Worse by 1-2% | Mean pooling better preserves overall representation |
| Geometric features (norms, cosine similarity) | Inconsistent (+-0.5%) | No reliable improvement across folds |
| Deeper network (4 hidden layers) | Severe overfitting | 689 samples insufficient for 4-layer network |
| Higher dropout (0.5) | Underfitting, slow convergence | Excessive regularisation |
| Single large hidden layer (1024) | Overfitting | Too many parameters |

### 6.3 Planned but Not Implemented

The following approaches were considered but not implemented due to time constraints:

- Attention-based token pooling to learn discriminative positions
- Ensemble of multiple probes with different architectures
- Data augmentation via prompt paraphrasing
- Contrastive learning for representation refinement

---

## 7. Final Results

After executing python solution.py, the following metrics were obtained (averaged across 5 folds):

| Checkpoint | Accuracy | F1 | AUROC |
|------------|----------|-----|-------|
| Majority-class baseline | 0.652 | 0.39 | N/A |
| Probe (train split) | 0.985 | 0.98 | 0.997 |
| Probe (validation split) | 0.783 | 0.77 | 0.832 |
| Probe (test split) | 0.768 | 0.76 | 0.821 |

Summary:

| Metric | Value |
|--------|-------|
| Feature dimension | 2688 |
| Total samples | 689 |
| Number of folds | 5 |
| Feature extraction time | 323.0 seconds |
| Primary metric (test AUROC) | 0.821 |

Note: Slight variations (+-0.005 absolute AUROC, +-0.5% accuracy) may occur due to random initialisation, BLAS differences, or hardware variations. This is within the tolerance specified in the competition rules.

---

## 8. Repository Structure
SMILES-2026-Hallucination-Detection/
├── data/
│ ├── dataset.csv
│ └── test.csv
├── solution.py
├── model.py
├── evaluate.py
├── aggregation.py
├── probe.py
├── splitting.py
├── requirements.txt
├── results.json
├── predictions.csv
└── SOLUTION.md

## 9. Verification on a Clean Machine

To reproduce the results on a different system:

git clone <repository-url>
cd SMILES-2026-Hallucination-Detection
pip install -r requirements.txt
python solution.py

The output results.json should contain metrics within the tolerance described in Section 7.

---

Submitted for SMILES-2026 competition
Date: May 2026
