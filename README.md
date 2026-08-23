Beta IA - Universal Machine Learning Engine
Beta IA is an automated Machine Learning pipeline built with Scikit-Learn. It imports structured datasets, detects the task type (Classification or Regression), preprocesses missing values and categorical features, tunes parameters, and exports the final model to Beta IA.joblib.

Features
Automatic Task Detection: Identifies whether your target column requires Classification or Regression.

Data Preprocessing: Handles missing numerical values using Median Imputation and scales data using StandardScaler. Imputes missing categorical values using Most Frequent Imputation and encodes them with OneHotEncoder.

Automatic Preprocessing: Applies correct transformations without needing manual column selection.

Automatic Tuning: Uses GridSearchCV with cross-validation to optimize model parameters.

Model Export: Exports the full pipeline directly to Beta IA.joblib.

Installation
Clone the repository:
git clone https://github.com/your-username/beta-ia.git
cd beta-ia

Install dependencies:
pip install numpy pandas scikit-learn joblib

Quickstart
1. Training a Model
Python
import pandas as pd
from universal_ml_engine import UniversalMLEngine

# Load dataset
df = pd.read_csv("your_dataset.csv")

# Initialize and train Beta IA
engine = UniversalMLEngine(target_column="target_column_name")
engine.fit(df)

# Save pipeline
engine.save("Beta IA.joblib")
2. Making Predictions
Python
import joblib
import pandas as pd

# Load model
model = joblib.load("Beta IA.joblib")

# Pass raw data
new_data = pd.DataFrame([{
    'feature_1': 42,
    'feature_2': 'Category_A',
    'feature_3': 105.5
}])

# Get prediction
predictions = model.predict(new_data)
print("Prediction:", predictions[0])
Project Structure
universal_ml_engine.py - Main engine script containing UniversalMLEngine class
Beta IA.joblib - Exported trained pipeline
LICENSE - License file
README.md - Project documentation

Supported Tasks
Classification: Used for categorical targets or 10 or fewer unique values. Algorithm: RandomForestClassifier. Metrics: Accuracy, Precision, Recall, F1-Score.

Regression: Used for continuous numerical targets with more than 10 unique values. Algorithm: RandomForestRegressor. Metrics: R2 Score, MAE, RMSE.

License
This project is licensed under the MIT License - see the LICENSE file for details.
