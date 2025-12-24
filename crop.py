import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("Crop_recommendation.csv")

print(" Dataset Preview:\n", data.head())
print("\n Dataset Info:\n")
print(data.info())
print("\n Dataset Statistics:\n", data.describe())

X = data.drop(columns=['label'])
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n Model Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

sample = pd.DataFrame([[90, 40, 40, 25, 80, 6.5, 200]], columns=X.columns)

prediction = model.predict(sample)
print("\n Recommended Crop:", prediction[0])


