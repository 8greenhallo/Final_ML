# Final Machine Learning Project (2024)
Models for Stock Price Prediction

## 📌 Project Overview
This project investigates **deep learning architectures for stock price prediction** using time-series financial data. The goal is to evaluate how different neural network architectures capture **temporal dependencies and nonlinear patterns** in stock market behavior.

Multiple models are implemented and compared, including **Feedforward Neural Networks, RNN, LSTM, WaveNet-based models, and Hybrid ConvLSTM architectures**. The project focuses on evaluating model performance through **training dynamics, prediction accuracy, and residual analysis**.

The implementation is built using **PyTorch**, with visualization utilities for analyzing training behavior and model predictions.

---

## 📜 Abstract
Predicting stock prices is a challenging task due to the **high volatility, noise, and temporal dependencies** inherent in financial markets. Traditional statistical models often fail to capture these complex dynamics.

This project explores several **deep learning architectures** designed for time-series modeling, including:

- Recurrent Neural Networks (RNN)
- Long Short-Term Memory networks (LSTM)
- WaveNet-inspired dilated convolution models
- Hybrid ConvLSTM architectures
- Feedforward Neural Networks as baselines

Each model is trained and evaluated on financial data, and their predictive capabilities are analyzed using metrics such as **RMSE, MAE, MAPE, R², and directional accuracy**.

---

## 🚀 Key Features

- Implementation of **multiple deep learning architectures** for time-series prediction.
- **Attention mechanisms** integrated into RNN and LSTM models.
- **WaveNet-style dilated convolutions** for long-range temporal modeling.
- **Hybrid ConvLSTM architecture** combining convolutional and recurrent learning.
- **Advanced neural network training techniques**, including:
  - Dropout regularization
  - Layer normalization
  - Kaiming/Xavier weight initialization
  - Gradient clipping
- Visualization tools for:
  - Training vs validation loss
  - Prediction vs actual prices
  - Model performance comparison
  - Residual analysis

---

## 📁 Project Structure

```
├── Models.py              # Neural network model implementations
│
├── Plots.py               # Visualization utilities for training and evaluation
│
├── Q1.ipynb               # Experiment notebook (baseline models)
├── Q2.ipynb               # Additional experiments and evaluation
├── LSTM.ipynb             # LSTM-focused experiment notebook
│
├── README.md              # Project documentation
```

---

## 🧠 Models Implemented

## 📚 Contributors
| Name               | Role                  |
|--------------------|----------------------|
| **Le Dang Nguyen** | FFNN, WaveNet, Documentation, Planing |
| **Vo Gia Huy**    | RNN, WaveNet, Data Collection, Running Experiments |
| **Vu Ngoc Tra My** | LSTM, ConvLSTM, Data Analysis, Result Visualization |

### 1️⃣ Feedforward Neural Network (FFNN)

A deep fully connected neural network used as a **baseline model**.

Architecture highlights:
- Multiple dense layers
- Layer normalization
- GELU activation
- Dropout regularization
- Kaiming weight initialization

---

### 2️⃣ Recurrent Neural Network (RNN)

A multi-layer RNN architecture enhanced with:

- **Multi-head attention**
- Residual connections
- Gradient checkpointing for memory efficiency

The attention mechanism allows the model to focus on **important temporal patterns** within sequences.

---

### 3️⃣ Long Short-Term Memory (LSTM)

An advanced LSTM model with:

- Multi-head self-attention
- Layer normalization
- Feed-forward transformation layers

This architecture improves the model's ability to learn **long-term temporal dependencies** in financial time series.

---

### 4️⃣ WaveNet-based Model

Inspired by the **WaveNet architecture**, this model uses:

- **Dilated convolutions**
- Residual connections
- Skip connections

Dilated convolutions allow the model to capture **long-range temporal dependencies without recurrent layers**.

---

### 5️⃣ Hybrid ConvLSTM Model

A hybrid architecture combining:

- **ConvLSTM cells** for spatiotemporal modeling
- **Temporal convolution layers**
- Fully connected prediction layers

This model captures both:

- **temporal dependencies**
- **local feature patterns**

within financial sequences.

---

## 📊 Visualization and Analysis

The project includes visualization tools for model evaluation.

### Training Curves
Displays training and validation loss to monitor convergence.

### Prediction Visualization
Plots predicted stock prices against actual prices for qualitative evaluation.

### Model Comparison
Compares different models based on:

- RMSE
- MAE
- MAPE
- R²
- Directional Accuracy

### Residual Analysis
Residual plots help identify:

- systematic prediction errors
- bias in model predictions

These visualizations are implemented in **`Plots.py`**.

---

## 🛠️ Installation Guide

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/stock-price-prediction.git
cd stock-price-prediction
```

---

### 2️⃣ Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install torch matplotlib numpy pandas scikit-learn
```

---

### 4️⃣ Run Experiments

Open the notebooks to run experiments:

```
Q1.ipynb
Q2.ipynb
LSTM.ipynb
```

These notebooks contain:

- data preprocessing
- model training
- evaluation
- visualization

---

## 📈 Evaluation Metrics

Model performance is evaluated using several metrics:

| Metric | Description |
|------|------|
| **RMSE** | Root Mean Square Error |
| **MAE** | Mean Absolute Error |
| **MAPE** | Mean Absolute Percentage Error |
| **R²** | Coefficient of determination |
| **Directional Accuracy** | Correct prediction of price movement direction |

---

## 🧪 Experimental Goals

The experiments aim to:

- Compare different **deep learning architectures for time-series prediction**
- Analyze how model design affects **prediction accuracy**
- Evaluate the impact of **attention mechanisms and convolutional structures**
- Study **training stability and generalization performance**

---

## 📚 Technologies Used

- **Python**
- **PyTorch**
- **Matplotlib**
- **NumPy**
- **Jupyter Notebook**

---

## 🎯 Future Work

Possible future extensions include:

- Incorporating **Transformer-based architectures**
- Using **multi-stock datasets** for cross-market learning
- Applying **feature engineering with technical indicators**
- Developing **ensemble models for improved prediction accuracy**

---

## 📝 License

This project is intended for **educational and research purposes**.
