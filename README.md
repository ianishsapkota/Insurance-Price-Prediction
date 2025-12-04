# Insurance Price Prediction

A machine learning project that predicts insurance charges based on various customer attributes using Linear Regression.

## Dataset

The project uses the `insurance.csv` dataset containing 1340 records with the following features:

### Features
- **age**: Age of the insurance holder
- **sex**: Gender (male/female)
- **bmi**: Body Mass Index
- **children**: Number of children/dependents
- **smoker**: Smoking status (yes/no)
- **region**: Geographic region (southwest, southeast, northwest, northeast)

### Target Variable
- **charges**: Medical insurance charges billed to the customer

## Project Overview

This project implements a Linear Regression model to predict insurance charges based on customer demographics and health information. The model handles both categorical and numerical features using appropriate preprocessing techniques.

## Technologies Used

- **Python**
- **NumPy**: For numerical operations
- **Pandas**: For data manipulation and analysis
- **Scikit-learn**: For machine learning model and preprocessing
  - `LinearRegression`: Main prediction model
  - `ColumnTransformer`: For feature transformation pipeline
  - `OneHotEncoder`: For categorical feature encoding
  - `train_test_split`: For splitting data into training and testing sets

## Model Architecture

### Data Preprocessing
1. **Categorical Features**: `sex`, `smoker`, `region` are encoded using One-Hot Encoding
2. **Numerical Features**: `age`, `bmi`, `children` are passed through without transformation
3. **Column Transformer**: Applies One-Hot Encoding to columns [1, 4, 5] (sex, smoker, region indices)

### Model Training
- **Algorithm**: Linear Regression
- **Train-Test Split**: 80-20 split
- **Random State**: 0 (for reproducibility)

## Code Structure

The `main.py` file contains:
1. Data loading from `insurance.csv`
2. Feature and target variable separation
3. Column transformation setup for categorical encoding
4. Train-test split (80% training, 20% testing)
5. Linear Regression model training
6. Prediction on test data
7. Output of predictions

## How to Run

1. Ensure you have the required libraries installed:
```bash
pip install numpy pandas scikit-learn
```

2. Place the `insurance.csv` file in the same directory as `main.py`

3. Run the script:
```bash
python main.py
```

4. The script will output predicted insurance charges for the test set

## Model Details

- **Input Features**: 11 features after one-hot encoding (3 numerical + 8 encoded categorical)
- **Output**: Predicted insurance charges in dollars
- **Model Type**: Supervised Learning - Regression
