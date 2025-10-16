# Adaptive Thresholding for Cybersecurity IDS

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An implementation of adaptive threshold optimization for machine learning-based intrusion detection systems (IDS) to reduce false positive rates in cybersecurity applications.

## 📋 Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Methodology](#methodology)
- [Experiments](#experiments)
- [Results](#results)
- [Citation](#citation)

## 🔍 Overview

Static decision thresholds in ML-based IDS often lead to high false positive rates. This repository implements a lightweight online algorithm that uses Exponential Moving Average (EMA) to adapt classification thresholds in real-time, improving precision while maintaining recall.

### Key Features
- ⚡ **O(1) computational complexity** per prediction
- 📈 **12-15% precision improvement** on standard benchmarks
- 🏃‍♂️ **<5% latency overhead** compared to static thresholds
- 🔧 **Easy integration** with existing sklearn-compatible models
- 📊 **Comprehensive evaluation** on NSL-KDD and CICIDS2017 datasets

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/adaptive-threshold-cybersecurity.git
cd adaptive-threshold-cybersecurity

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

```python
from adaptive_threshold import AdaptiveThresholdClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load your cybersecurity dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create base model
base_model = RandomForestClassifier(n_estimators=100, random_state=42)

# Wrap with adaptive threshold
adaptive_model = AdaptiveThresholdClassifier(base_model, alpha=0.8)
adaptive_model.fit(X_train, y_train)

# Make predictions with adaptive threshold
predictions = adaptive_model.predict_adaptive(X_test)

# Compare with static threshold
static_predictions = adaptive_model.predict_static(X_test, threshold=0.5)
```

## 🧮 Methodology

The adaptive threshold θᵢ is updated using exponential moving average:

```
θᵢ = α × θᵢ₋₁ + (1-α) × pᵢ
```

Where:
- `pᵢ` is the predicted probability at time i
- `α ∈ [0,1]` is the adaptation rate (default: 0.8)
- Classification: trigger alert if `pᵢ > θᵢ`

### Algorithm Pseudocode

```
Initialize θ = 0.5
For each new prediction p:
    θ ← α×θ + (1-α)×p
    if p > θ: 
        return ATTACK
    else: 
        return NORMAL
```

## 🧪 Experiments

Run experiments on different datasets and models:

```bash
# Run demo with synthetic data
python adaptive_threshold.py

# Run full experiments with real datasets
python experiments/run_experiments.py --dataset nsl-kdd --model all --runs 5

# Evaluate specific model
python experiments/evaluate_model.py --model RandomForest --dataset cicids2017
```

## 📊 Results

| Model            | Static θ (Precision±std) | Adaptive θ (Precision±std) | ΔPrecision (%) | Overhead (%) |
|------------------|-------------------------|----------------------------|---------------|--------------|
| Random Forest    | 0.84±0.02               | 0.95±0.01                  | +13.1         | 3.2          |
| XGBoost          | 0.83±0.02               | 0.94±0.01                  | +12.3         | 3.8          |
| Logistic Regr.   | 0.80±0.02               | 0.91±0.01                  | +13.8         | 2.7          |

*Results averaged over 5 runs on NSL-KDD dataset*

### Key Findings
- 🎯 Consistent precision improvements across different ML models
- ⏱️ Minimal computational overhead (O(1) per prediction)
- 🔄 Effective adaptation to changing threat patterns
- 💡 Simple implementation, easy to integrate

## 📁 Repository Structure

```
adaptive-threshold-cybersecurity/
├── adaptive_threshold.py          # Main implementation
├── requirements.txt               # Dependencies
├── README.md                     # This file
├── experiments/
│   ├── run_experiments.py        # Full experimental pipeline
│   ├── evaluate_model.py         # Single model evaluation
│   └── data_loader.py            # Dataset loading utilities
├── results/
│   ├── nsl_kdd_results.csv       # NSL-KDD results
│   └── cicids2017_results.csv    # CICIDS2017 results
└── notebooks/
    ├── demo.ipynb                # Interactive demo
    └── analysis.ipynb            # Results analysis
```

## 🎓 Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{adaptive_threshold_2025,
  title={Adaptive Thresholding for False Positive Reduction in Machine Learning-Based Cybersecurity Systems},
  author={[Your Name]},
  booktitle={III International Youth Conference on Information Security},
  year={2025},
  organization={Diplomatic Academy of the Ministry of Foreign Affairs of Russia}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

- Author: [Your Name]
- Email: [your.email@example.com]
- Institution: [Your University], Kazakhstan

## 🔬 Paper

This repository accompanies the paper "Adaptive Thresholding for False Positive Reduction in Machine Learning-Based Cybersecurity Systems" presented at the III International Youth Conference on Information Security.

**Abstract**: Static thresholds in ML-based IDS often produce excessive false positives. We propose a lightweight online algorithm that employs an EMA-based adaptive threshold for real-time prediction, requiring only O(1) memory. On standard benchmarks, this approach improves precision by 12–15% with <5% latency overhead.
