
# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load Wine Dataset
wine = load_wine()

X = wine.data
y = wine.target

# Print dataset information
print("Number of Samples:", X.shape[0])
print("Number of Features:", X.shape[1])
print("Number of Classes:", len(np.unique(y)))

print("\nFeature Names:")
print(wine.feature_names)

# Step 2: Split Dataset (70% training, 30% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Step 3: Scale Features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Train Models

# KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)

# Decision Tree
dt = DecisionTreeClassifier(max_depth=4, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# Step 5: Display Accuracy Table
results = pd.DataFrame({
    "Model": ["KNN (k=5)", "Decision Tree", "Random Forest"],
    "Accuracy": [knn_acc, dt_acc, rf_acc]
})

print("\nModel Accuracy Comparison:")
print(results.to_string(index=False))

# Step 6: Try KNN for k = 1 to 20
k_values = range(1, 21)
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    accuracies.append(acc)

# Find best k
best_index = np.argmax(accuracies)
best_k = list(k_values)[best_index]
best_accuracy = accuracies[best_index]

print("\nBest K:", best_k)
print("Best KNN Accuracy:", best_accuracy)

# Step 7: Plot Accuracy vs K
plt.plot(list(k_values), accuracies, marker='o')

plt.xlabel("Value of K")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs K")
plt.xticks(range(1, 21))
plt.grid(True)
plt.show()
