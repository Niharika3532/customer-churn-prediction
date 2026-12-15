# Customer Churn Prediction using ANN

## Project Overview
This project predicts whether a customer is likely to leave a company's services or continue using them using an Artificial Neural Network (ANN).

It also includes an interactive Streamlit dashboard where users can enter customer details and get churn predictions.

## Dataset
The dataset contains 64,374 customer records.

**Features used:**
- Age
- Gender
- Tenure
- Usage Frequency
- Support Calls
- Payment Delay
- Contract Length
- Total Spend

**Target:** Churn (0 = No Churn, 1 = Churn)

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras
- Optuna
- Streamlit
- Matplotlib and Seaborn

## Project Workflow
1. Data loading and preprocessing
2. Exploratory Data Analysis
3. Feature selection
4. Data splitting
5. Feature scaling and encoding
6. ANN model development
7. Hyperparameter tuning using Optuna
8. Model evaluation
9. Streamlit dashboard development

## ANN Architecture
- Input Layer: 11 features
- Hidden Layer 1: 16 neurons (ReLU)
- Hidden Layer 2: 8 neurons (ReLU)
- Output Layer: 1 neuron (Sigmoid)

**Optimizer:** Adam  
**Loss Function:** Binary Crossentropy

## Model Performance

**Test Accuracy: 95.69%**

| Metric | Churn Class |
|---|---:|
| Precision | 94% |
| Recall | 97% |
| F1-score | 96% |

## Streamlit Application
The dashboard allows users to:
- Enter customer details.
- Adjust the prediction threshold.
- Predict customer churn.
- View churn probability and prediction results.

## Future Improvements
- Experiment with different ANN architectures.
- Improve hyperparameter tuning.
- Apply explainable AI techniques.


## Conclusion
This project demonstrates an end-to-end customer churn prediction system using deep learning, model evaluation, hyperparameter tuning, and Streamlit.
