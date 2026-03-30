 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

sns.set(style="whitegrid")
np.random.seed(42)
num_customers = 500
CustomerID = [f"CUST{i:04d}" for i in range(1, num_customers+1)]
Gender = np.random.choice(["Male", "Female"], size=num_customers)
SeniorCitizen = np.random.choice([0,1], size=num_customers, p=[0.85,0.15])
Tenure = np.random.randint(1, 60, size=num_customers)  # months
MonthlyCharges = np.random.randint(20, 150, size=num_customers)

Subscription = np.random.choice(["Basic", "Standard", "Premium"], size=num_customers, p=[0.4, 0.4, 0.2])

Churn = np.random.choice([0,1], size=num_customers, p=[0.7,0.3])

ProfitFactor = 0.2
CLV = MonthlyCharges * Tenure * ProfitFactor

# Create DataFrame
df = pd.DataFrame({
    "CustomerID": CustomerID,
    "Gender": Gender,
    "SeniorCitizen": SeniorCitizen,
    "Tenure": Tenure,
    "MonthlyCharges": MonthlyCharges,
    "Subscription": Subscription,
    "Churn": Churn,
    "CLV": CLV
})

print("First 5 rows of dataset:")
print(df.head())

# -------------------------------
# STEP 2: Data Preprocessing
# -------------------------------

# Encode categorical variables
le_gender = LabelEncoder()
df["Gender_encoded"] = le_gender.fit_transform(df["Gender"])  # Male=1, Female=0

df = pd.get_dummies(df, columns=["Subscription"], drop_first=True)  # One-hot encoding Subscription

# Features and targets
features = ["Gender_encoded", "SeniorCitizen", "Tenure", "MonthlyCharges",
            "Subscription_Standard", "Subscription_Premium"]

X = df[features]
y_clv = df["CLV"]       # Regression target
y_churn = df["Churn"]   # Classification target

X_train_clv, X_test_clv, y_train_clv, y_test_clv = train_test_split(X, y_clv, test_size=0.3, random_state=42)
X_train_churn, X_test_churn, y_train_churn, y_test_churn = train_test_split(X, y_churn, test_size=0.3, random_state=42)

lin_reg = LinearRegression()
lin_reg.fit(X_train_clv, y_train_clv)
y_pred_clv = lin_reg.predict(X_test_clv)

# Polynomial Regression (degree 2)
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train_clv)
X_test_poly = poly.transform(X_test_clv)

poly_reg = LinearRegression()
poly_reg.fit(X_train_poly, y_train_clv)
y_pred_clv_poly = poly_reg.predict(X_test_poly)

print("\n---CLV Prediction Metrics---")
print("Linear Regression MSE:", mean_squared_error(y_test_clv, y_pred_clv))
print("Linear Regression MAE:", mean_absolute_error(y_test_clv, y_pred_clv))
print("Linear Regression R2:", r2_score(y_test_clv, y_pred_clv))

print("Polynomial Regression MSE:", mean_squared_error(y_test_clv, y_pred_clv_poly))
print("Polynomial Regression MAE:", mean_absolute_error(y_test_clv, y_pred_clv_poly))
print("Polynomial Regression R2:", r2_score(y_test_clv, y_pred_clv_poly))

plt.figure(figsize=(8,5))
plt.scatter(y_test_clv, y_pred_clv, color='blue', alpha=0.6, label="Linear")
plt.scatter(y_test_clv, y_pred_clv_poly, color='red', alpha=0.6, label="Polynomial")
plt.plot([y_test_clv.min(), y_test_clv.max()], [y_test_clv.min(), y_test_clv.max()], 'k--', lw=2)
plt.xlabel("Actual CLV")
plt.ylabel("Predicted CLV")
plt.title("Predicted vs Actual CLV")
plt.legend()
plt.savefig("clv_prediction.png")
plt.show()


log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_churn, y_train_churn)
y_pred_churn = log_reg.predict(X_test_churn)

print("\n---Churn Prediction Metrics---")
print("Accuracy:", accuracy_score(y_test_churn, y_pred_churn))
print("Confusion Matrix:\n", confusion_matrix(y_test_churn, y_pred_churn))
print("Classification Report:\n", classification_report(y_test_churn, y_pred_churn))

plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df, palette="Set2")
plt.title("Customer Churn Distribution")
plt.savefig("churn_distribution.png")
plt.show()

churn_coeff = pd.DataFrame({
    "Feature": features,
    "Coefficient": log_reg.coef_[0]
}).sort_values(by="Coefficient", ascending=False)

print("\nTop features affecting churn:")
print(churn_coeff)

clv_coeff = pd.DataFrame({
    "Feature": features,
    "Coefficient": lin_reg.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\nTop features affecting CLV:")
print(clv_coeff)

print("\n---Business Insights---")
print("1. Customers with higher tenure and monthly charges tend to have higher CLV.")
print("2. Senior citizens might have higher churn risk (check coefficient).")
print("3. Subscription type affects both churn and CLV; Premium customers may have higher CLV.")
print("4. Consider retention programs for high-risk churn customers to maximize revenue.")