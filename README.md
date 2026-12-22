# Customer Churn Prediction using ANN

## Project Overview

This project uses an Artificial Neural Network (ANN) to predict whether a customer is likely to stop using a company's services (churn) or continue using those services.

It also includes an interactive Streamlit dashboard that allows users to enter customer details and receive churn predictions along with churn and stay probability scores.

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
- Joblib

## Project Workflow

1. Data loading and inspection
2. Data preprocessing and cleaning
3. Exploratory Data Analysis (EDA)
4. Feature selection
5. Train, validation and test splitting
6. Feature scaling and categorical encoding
7. Original ANN model development
8. Hyperparameter tuning using Optuna
9. Final ANN model training
10. Model evaluation
11. Model and preprocessor saving
12. Streamlit dashboard development

## Data Preprocessing

- Removed CustomerID, Last Interaction and Subscription Type.
- Applied MinMaxScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used stratified train, validation and test splitting.

The eight original input features were transformed into eleven numerical features for the ANN model.

## ANN Architecture

The final model was developed using Optuna hyperparameter tuning.

- Input Layer: 11 features
- Hidden Layer 1: 30 neurons (ReLU)
- Dropout Layer
- Hidden Layer 2: 24 neurons (ReLU)
- Dropout Layer
- Output Layer: 1 neuron (Sigmoid)

**Optimizer:** RMSprop  
**Learning Rate:** 0.0014695  
**Dropout Rate:** 0.2232  
**Loss Function:** Binary Crossentropy

## Model Performance

**Optuna-Tuned ANN**

| Metric | Score |
|---|---:|
| Training Accuracy | 94.70% |
| Validation Accuracy | 94.94% |
| Test Accuracy | 94.61% |

## Streamlit Application

The project includes an interactive Streamlit dashboard with a dark-themed interface.

Users can:
- Enter customer details.
- Select gender and contract length.
- Adjust the churn prediction threshold.
- Predict whether a customer is likely to churn or stay.
- View churn and stay probability scores.
- View probability distributions.

The saved ANN model and preprocessing pipeline are loaded into the Streamlit application to generate predictions.

## Future Improvements

- Experiment with different ANN architectures.
- Improve hyperparameter tuning.
- Apply explainable AI techniques.

## Conclusion

This project demonstrates an end-to-end customer churn prediction system using Artificial Neural Networks, Optuna hyperparameter tuning, model evaluation and an interactive Streamlit dashboard.
