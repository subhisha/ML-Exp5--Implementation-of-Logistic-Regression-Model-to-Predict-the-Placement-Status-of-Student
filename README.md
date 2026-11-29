# Implementation-of Logistic Regression Model to Predict the Placement Status of Student

## AIM:
To build a Logistic Regression model that predicts whether a student will be Placed (1) or Not Placed (0) based on their academic and profile details.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Step 1: Import Required Libraries

Step 2: Load the Dataset

Step 3: Copy Data & Drop Unwanted Columns

Step 4: Check Data Quality

Step 5: Encode Categorical Variables

Step 6: Define Features (X) and Target (y)

Step 7: Split into Training and Testing Sets

Step 8: Build and Train Logistic Regression Model

Step 9: Make Predictions

Step 10: Evaluate the Model

Step 11: Predict for a New Student

## Program:
```
/*
Program to implement the the Logistic Regression Using Gradient Descent.
Developed by: Subhisha P
RegisterNumber:  212225040431
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
data = pd.read_csv("Placement_Data.csv")
print("First 5 rows of the dataset:")
print(data.head())
data1 = data.copy()

# Dropping 'sl_no' (serial number) and 'salary' (not needed for predicting placement)
data1 = data1.drop(["sl_no", "salary"], axis=1)

print("\nData after dropping 'sl_no' and 'salary':")
print(data1.head())
print("\nChecking for missing values (True = missing):")
print(data1.isnull().any())

print("\nNumber of duplicate rows:")
print(data1.duplicated().sum())
cat_cols = ["gender", "ssc_b", "hsc_b", "hsc_s", 
            "degree_t", "workex", "specialisation", "status"]

le = LabelEncoder()

for col in cat_cols:
    data1[col] = le.fit_transform(data1[col])

print("\nData after Label Encoding:")
print(data1.head())
X = data1.iloc[:, :-1]
y = data1["status"]

print("\nFeatures (X) sample:")
print(X.head())

print("\nTarget (y) sample:")
print(y.head())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

print("\nTraining and testing shapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
lr = LogisticRegression(solver="liblinear")

# Train the model
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

print("\nPredicted values (y_pred):")
print(y_pred)
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Classification Report: precision, recall, F1-score
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
new_student = [[1, 80, 1, 90, 1, 1, 90, 1, 0, 85, 1, 85]]

new_prediction = lr.predict(new_student)

print("\nPrediction for new student (0 = Not Placed, 1 = Placed):")
print(new_prediction[0])
*/
```

## Output:
![logistic regression using gradient descent](sam.png)
<img width="767" height="315" alt="Screenshot 2026-11-26 143603" src="https://github.com/user-attachments/assets/8131cecd-53d4-44c8-b635-9011e5a21a50" />
<img width="1266" height="320" alt="Screenshot 2026-11-26 143735" src="https://github.com/user-attachments/assets/e0ba6880-effc-40b3-83a2-5ff882e1de11" />
<img width="647" height="542" alt="Screenshot 2026-11-26 143621" src="https://github.com/user-attachments/assets/99d9e9ce-1137-4870-8e9e-f89ea1275e49" />
<img width="830" height="590" alt="Screenshot 2026-11-26 143631" src="https://github.com/user-attachments/assets/9fc99a17-12a6-44bb-bd8c-d2647536a521" />
<img width="768" height="696" alt="Screenshot 2026-11-26 143642" src="https://github.com/user-attachments/assets/32389eb9-4330-4bd2-99cf-bcef913644a5" />
<img width="587" height="355" alt="Screenshot 2026-11-26 143653" src="https://github.com/user-attachments/assets/017edf19-d2cc-47f4-9a4b-4665c3679daf" />
<img width="540" height="201" alt="Screenshot 2026-11-26 143659" src="https://github.com/user-attachments/assets/bb5a0a50-cae8-43c2-8bb0-5dca2a863653" />
<img width="763" height="227" alt="Screenshot 2026-11-26 143710" src="https://github.com/user-attachments/assets/2622071a-219c-4d68-829c-a4ea015f4d95" />
<img width="602" height="445" alt="Screenshot 2026-11-26 143720" src="https://github.com/user-attachments/assets/6f8dee03-347d-40ab-aab3-b1cad659732e" />
<img width="1266" height="320" alt="Screenshot 2026-11-26 143735" src="https://github.com/user-attachments/assets/d8975a56-3102-4365-b421-899c72d5f99b" />


## Result:
Thus the program to implement the the Logistic Regression Using Gradient Descent is written and verified using python programming.

