from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class UniversalMLEngine:
    """
    Universal and Autonomous Machine Learning Engine.
    Handles Classification (binary & multi-class) and Regression tasks.
    """

    def __init__(self, target_column: str, problem_type: str = 'auto'):
        self.target_column = target_column
        self.problem_type = problem_type
        self.pipeline = None
        self.best_model = None

    def _detect_problem_type(self, y: pd.Series) -> str:
        """Automatically detects whether the task is Classification or Regression."""
        if self.problem_type != 'auto':
            return self.problem_type

        # If object/categorical dtype or 10 or fewer unique values -> Classification
        if y.dtype == 'object' or y.dtype.name == 'category' or y.nunique() <= 10:
            return 'classification'
        return 'regression'

    def build_pipeline(self, problem_type: str) -> Pipeline:
        """Builds a dynamic pipeline tailored to column types and task nature."""
        
        # Numeric preprocessing: Median imputation + Standard scaling
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        # Categorical preprocessing: Most frequent imputation + One-Hot Encoding
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        # Composite ColumnTransformer
        preprocessor = ColumnTransformer(transformers=[
            ('num', num_transformer, make_column_selector(dtype_include=np.number)),
            ('cat', cat_transformer, make_column_selector(dtype_include=['object', 'category']))
        ])

        # Algorithm selection based on task type
        if problem_type == 'classification':
            estimator = RandomForestClassifier(random_state=42)
        else:
            estimator = RandomForestRegressor(random_state=42)

        return Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', estimator)
        ])

    def fit(self, df: pd.DataFrame):
        """Trains and optimizes the model autonomously."""
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        self.problem_type = self._detect_problem_type(y)
        print(f"\n🎯 Detected Problem Type: {self.problem_type.upper()}")

        stratify = y if self.problem_type == 'classification' and y.nunique() > 1 else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )

        pipeline = self.build_pipeline(self.problem_type)

        param_grid = {
            'model__n_estimators': [50, 100],
            'model__max_depth': [None, 10],
            'model__min_samples_split': [2, 5]
        }

        scoring = 'accuracy' if self.problem_type == 'classification' else 'r2'

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=3,
            scoring=scoring,
            n_jobs=-1
        )

        grid_search.fit(X_train, y_train)
        self.best_model = grid_search.best_estimator_

        print("✅ Universal model successfully trained!")
        print(f"Best Hyperparameters: {grid_search.best_params_}")

        # Automatic evaluation
        self.evaluate(X_test, y_test)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series):
        """Displays relevant metrics based on problem type."""
        predictions = self.best_model.predict(X_test)

        print("\n" + "="*45)
        print(" 📊 UNIVERSAL ENGINE EVALUATION ")
        print("="*45)

        if self.problem_type == 'classification':
            print(f"Accuracy Score: {accuracy_score(y_test, predictions):.2%}")
            print("\n--- Classification Report ---")
            print(classification_report(y_test, predictions))
        else:
            r2 = r2_score(y_test, predictions)
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            print(f"R² Score (Explained Variance): {r2:.3f}")
            print(f"Mean Absolute Error (MAE)     : {mae:.2f}")
            print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

    def save(self, filepath: str = "Beta IA.joblib"):
        """Saves the complete pipeline."""
        joblib.dump(self.best_model, filepath)
        print(f"💾 Model saved to: {Path(filepath).resolve()}")


# =====================================================================
# USAGE DEMONSTRATION ON TWO DIFFERENT TASKS
# =====================================================================
if __name__ == "__main__":
    np.random.seed(42)
    n = 150

    # TASK 1: REGRESSION (House Price Prediction)
    df_housing = pd.DataFrame({
        'area': np.random.randint(20, 150, size=n),
        'bedrooms': np.random.randint(1, 5, size=n),
        'neighborhood': np.random.choice(['Downtown', 'North', 'South', 'West'], size=n),
        'price': np.random.randint(100000, 500000, size=n)  # Continuous target
    })

    print("--- 1. RUNNING REGRESSION TASK ---")
    engine_housing = UniversalMLEngine(target_column='price')
    engine_housing.fit(df_housing)
    engine_housing.save("Beta IA.joblib")

    # TASK 2: CLASSIFICATION (Customer Churn Prediction)
    df_churn = pd.DataFrame({
        'tenure': np.random.randint(1, 72, size=n),
        'monthly_charges': np.random.randint(30, 120, size=n),
        'contract_type': np.random.choice(['Monthly', 'Yearly'], size=n),
        'churn': np.random.choice(['Yes', 'No'], size=n)  # Categorical target
    })

    print("\n--- 2. RUNNING CLASSIFICATION TASK ---")
    engine_churn = UniversalMLEngine(target_column='churn')
    engine_churn.fit(df_churn)
    engine_churn.save("Beta IA.joblib")