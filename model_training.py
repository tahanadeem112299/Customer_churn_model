import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
import joblib

file = pd.read_csv("training_data.csv")
data = pd.DataFrame(file)


x = data[['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
          'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'tenure', 'Contract', 'PaperlessBilling',
          'PaymentMethod', 'MonthlyCharges', 'TotalCharges']].copy()


x['TotalCharges'] = pd.to_numeric(x['TotalCharges'], errors='coerce')

y = data['Churn']


x_alpha = ['gender', 'Partner', 'Dependents', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
           'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod']

x_num = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']

x_alpha_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

x_num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

transform = ColumnTransformer([
    ('cat', x_alpha_pipeline, x_alpha),
    ('num', x_num_pipeline, x_num)
])
main_pipeline=Pipeline([
    ('preprocess',transform),
    ('model',GradientBoostingClassifier())
])
le = LabelEncoder()
y_values = le.fit_transform(y)

# Train-test split karo
X_train, X_test, y_train, y_test = train_test_split(x, y_values, test_size=0.1, random_state=42, stratify=y_values)
final_model=main_pipeline.fit(X_train, y_train)
joblib.dump(final_model, "telecom_model.pkl")
print("mode saved successfully")