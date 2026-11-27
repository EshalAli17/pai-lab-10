
# Import libraries
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report

# Step 1: Load Dataset
data = load_breast_cancer()

X = data.data
y = data.target

print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", data.target_names)

# Step 2: Split Dataset (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 3: Train Decision Tree
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 4: Predictions
y_pred = model.predict(X_test)

# Step 5: Own Confusion Matrix Function
def confusion(y_true, y_pred):

    TP = 0
    TN = 0
    FP = 0
    FN = 0

    for actual, predicted in zip(y_true, y_pred):

        if actual == 1 and predicted == 1:
            TP += 1

        elif actual == 0 and predicted == 0:
            TN += 1

        elif actual == 0 and predicted == 1:
            FP += 1

        elif actual == 1 and predicted == 0:
            FN += 1

    return TP, TN, FP, FN


# Step 6: Calculate TP, TN, FP, FN
TP, TN, FP, FN = confusion(y_test, y_pred)

print("\nConfusion Matrix Values:")
print("TP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)


# Step 7: Own Precision Function
def precision():
    return TP / (TP + FP) if (TP + FP) != 0 else 0


# Step 8: Own Recall Function
def recall():
    return TP / (TP + FN) if (TP + FN) != 0 else 0


# Step 9: Own F1 Function
def f1():
    p = precision()
    r = recall()

    return (2 * p * r) / (p + r) if (p + r) != 0 else 0


# Step 10: Accuracy Function
def accuracy():
    total = TP + TN + FP + FN
    return (TP + TN) / total if total != 0 else 0


print("\nManual Evaluation Metrics:")
print("Accuracy:", accuracy())
print("Precision:", precision())
print("Recall:", recall())
print("F1 Score:", f1())


# Step 11: Verify using sklearn
print("\nSklearn Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nSklearn Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))
