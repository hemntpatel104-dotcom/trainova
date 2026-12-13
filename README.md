# 🚀 Trainova — Explainable No-Code AutoML Platform

### From Raw Data to Reliable Machine Learning Models.

Trainova is an explainable, no-code AutoML platform designed to simplify the machine learning workflow. It aims to help users transform raw tabular datasets into meaningful insights and predictive models through an intuitive interface.

Instead of manually performing every step of a machine learning pipeline, Trainova aims to automate data exploration, preprocessing, model training, evaluation, and prediction — while keeping the process understandable and transparent.

**Built with Python and Streamlit. Designed to make Machine Learning more accessible.**

---

## ✨ Key Features

### ✅ Currently Implemented

- **CSV Data Loading:** Upload and validate tabular CSV datasets.
- **Dataset Overview:** Automatically generate dataset summaries and statistical information.
- **Data Profiling:** Identify numerical, categorical, and other feature types.
- **Data Quality Analysis:** Detect missing values, duplicate records, and potential outliers.
- **Correlation Analysis:** Explore relationships between numerical features.
- **Input Validation:** Handle empty, invalid, and unsupported dataset inputs.

### 🔮 Upcoming Features

- **Smart Preprocessing:** Automated missing-value handling, encoding, and feature scaling.
- **Automatic Task Detection:** Identify classification and regression problems.
- **Multi-Model Training:** Train and compare multiple machine learning algorithms.
- **Hyperparameter Tuning:** Optimize model performance.
- **Model Evaluation:** Cross-validation and comprehensive evaluation metrics.
- **Model Leaderboard:** Compare models and identify the best-performing model.
- **Explainable AI:** Feature importance and SHAP-based model explanations.
- **Prediction Studio:** Generate predictions using trained models.
- **Model Registry:** Save and manage trained machine learning models.
- **Python Code Export:** Generate reusable Python training scripts.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization |
| Pytest | Testing and validation |

---

## 🏗️ Project Architecture

Trainova follows a modular architecture to keep individual components organized, reusable, and easy to maintain.

```text
Trainova/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
│
├── core/
│   ├── data_loader.py
│   └── data_profiler.py
│
├── modules/
│
├── utils/
│
├── tests/
│
├── docs/
│   └── ARCHITECTURE.md
│
├── uploads/
├── models/
└── exports/
```

---

## ⚙️ Getting Started

Follow these steps to set up Trainova locally.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/trainova.git
```

### 2. Navigate to the Project

```bash
cd trainova
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Tests

```bash
pytest -v
```

The current data loader and data profiler test suites pass all 12 tests.

> The Streamlit application interface and complete execution workflow are currently under development.

---

## 🧪 Testing

Trainova uses Pytest to validate its core functionality.

| Module | Tests | Status |
|---|---:|---|
| CSV Data Loader | 4 | Passed |
| Data Profiler | 8 | Passed |
| **Total** | **12** | **12/12 Passed** |

Testing covers dataset loading, validation, profiling, data quality checks, and invalid input handling.

---

## 🎯 Project Goals

Trainova is being developed with the following goals:

- Simplify the end-to-end machine learning workflow.
- Reduce repetitive manual preprocessing tasks.
- Make model comparison easier.
- Improve transparency through explainable AI.
- Make machine learning accessible without requiring extensive coding knowledge.
- Provide a modular and extensible AutoML architecture.

---

## 🗺️ Development Roadmap

- [x] Project foundation and environment setup
- [x] CSV data loader
- [x] Dataset validation
- [x] Automated data profiling
- [x] Core module testing
- [ ] Interactive Streamlit dashboard
- [ ] Automated preprocessing
- [ ] Classification and regression detection
- [ ] Multi-model training engine
- [ ] Hyperparameter optimization
- [ ] Model evaluation and leaderboard
- [ ] Explainable AI integration
- [ ] Prediction interface
- [ ] Model management and Python code export

---

## 📌 Project Status

**Trainova is actively under development.**

The initial data ingestion and profiling components have been implemented and tested. Further development is focused on building the preprocessing pipeline and automated machine learning engine.

Features listed in the upcoming section and roadmap are planned, not yet available.

---

## 👨‍💻 Author

**Hemant Patel**

B.Tech Computer Science & Engineering (AI)

Interested in Machine Learning, Python Development, and Generative AI.

---

⭐ If you find this project interesting, consider giving the repository a star!
