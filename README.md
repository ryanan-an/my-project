# Explainable Hybrid CNN-LSTM Model for Renewable Energy Forecasting

An explainable hybrid CNN-LSTM framework for joint solar and wind power forecasting, enabling carbon emission reduction in zero-carbon smart cities.

## Overview

This project develops a hybrid Convolutional Neural Network - Long Short-Term Memory (CNN-LSTM) model for forecasting multi-source renewable energy (solar and wind power). The convolutional layers extract local temporal patterns from meteorological variables, while the LSTM layers model sequential dependencies over longer horizons. Local Interpretable Model-agnostic Explanations (LIME) is applied to improve transparency and explain how input variables influence predictions.

**Key Result:** The hybrid model achieves a MAPE of less than 3% for next-day forecasting, outperforming standalone LSTM, CNN, ARIMA, Random Forest, and SVR models.

## Project Structure

```
.
├── CNN-LSTM Model.py                          # Main model implementation
├── Dataset/
│   ├── DHI, DNI, GHI.csv                      # Solar irradiance components
│   ├── Solar data.csv                         # General solar data
│   ├── Temp, Pre, WD, WS.csv                  # Meteorological data (Temperature, Pressure, Wind Direction, Wind Speed)
│   └── Wind Power.csv                         # Wind power generation data
├── Figures/
│   ├── Figure1.png / Figure1.py               # Data Preprocessing Pipeline
│   ├── Figure2.png / Figure2.py               # CNN-LSTM Architecture
│   ├── Figure3.png                            # CNN Layer Illustration
│   ├── Figure4.png                            # LSTM Cell Architecture
│   ├── Figure5.png                            # Solar Power Prediction vs Actual
│   ├── Figure6.png                            # Wind Power Prediction vs Actual
│   ├── Figure7.png                            # LIME Explanation - Sample 0
│   ├── Figure8.png                            # LIME Explanation - Sample 100
│   ├── Figure9.png                            # LIME Explanation - Sample 150
│   ├── cnn.drawio                             # CNN architecture diagram source
│   └── lstm.drawio                            # LSTM architecture diagram source
└── Explainable Hybrid CNN-LSTM Model...docx    # Full research paper
```

## Methodology

### Data Sources

- **NSRDB** (National Solar Radiation Database): Hourly solar irradiance data (GHI, DNI, DHI)
- **WIND Toolkit**: Wind speed/direction profiles and power density at 2km x 2km resolution
- **Coverage**: 2018-2023, ~52,560 hourly data points per site across desert, temperate, and coastal climates

### Data Preprocessing Pipeline

1. **Missing value handling** - Linear interpolation for features with <2% missing rate
2. **Outlier removal** - IQR method with 1.5xIQR threshold
3. **Min-Max normalization** - All features scaled to [0, 1]
4. **Sequence construction** - Sliding windows of 24-168 hours for 1-24 hour ahead prediction
5. **Chronological split** - 80% training / 20% test in strict time order

### Model Architecture

```
Input (T x N) → Conv1D (32 filters, k=3, ReLU) → MaxPool (2)
             → Conv1D (64 filters, k=3, ReLU) → MaxPool (2)
             → LSTM Layer 1 (64 units, dropout=0.3)
             → LSTM Layer 2 (32 units)
             → Dense (1) → Output (predicted power)
```

### Explainability

LIME (Local Interpretable Model-agnostic Explanations) is used to quantify each feature's contribution to individual predictions:
- **Red bars**: Positive contributions (increase predicted value)
- **Blue bars**: Negative contributions (decrease predicted value)

Key findings:
- DNI and DHI contribute ~30% of total feature weight
- Lagged historical solar power accounts for >20%
- LIME reveals distinct driving patterns for daytime vs. nighttime predictions

## Performance

### Solar Power Forecasting (24-hour horizon)

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|----|
| **Hybrid CNN-LSTM** | **0.078** | **0.115** | **2.3%** | **0.972** |
| Standalone LSTM | 0.095 | 0.132 | 3.8% | 0.953 |
| 1D-CNN | 0.110 | 0.145 | 4.5% | 0.942 |
| ARIMA | 0.142 | 0.169 | 5.3% | 0.872 |
| Random Forest | 0.087 | 0.129 | 3.1% | 0.962 |

## Requirements

- Python 3.10
- TensorFlow 2.15
- scikit-learn
- LIME
- NumPy
- Pandas
- Matplotlib

## Installation

```bash
pip install tensorflow==2.15 scikit-learn lime numpy pandas matplotlib
```

## Usage

```bash
# Run the main model
python "CNN-LSTM Model.py"
```
