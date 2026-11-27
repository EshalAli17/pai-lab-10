
# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load Digits Dataset
digits = load_digits()

X = digits.data
y = digits.target

print("Number of Samples:", X.shape[0])
print("Number of Features:", X.shape[1])
print("Number of Classes:", len(np.unique(y)))

# Step 2: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 3: Scale Data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4: PCA with 2 Components
pca_2 = PCA(n_components=2)

X_2d = pca_2.fit_transform(
    scaler.fit_transform(X)
)

# Plot 2D PCA
plt.figure(figsize=(8, 6))

plt.scatter(
    X_2d[:, 0],
    X_2d[:, 1],
    c=y,
    cmap='tab10',
    s=15
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Digits Dataset - PCA 2D")
plt.colorbar(label="Digit")
plt.show()

# Step 5: Find Components for 95% Variance
pca_95 = PCA(n_components=0.95)

X_train_95 = pca_95.fit_transform(X_train_scaled)
X_test_95 = pca_95.transform(X_test_scaled)

print("\nComponents Required for 95% Variance:",
      pca_95.n_components_)

print("Explained Variance:",
      sum(pca_95.explained_variance_ratio_))

# Step 6: KNN on Original 64 Features

start = time.time()

knn_original = KNeighborsClassifier(n_neighbors=5)
knn_original.fit(X_train_scaled, y_train)

train_time_original = time.time() - start

start = time.time()

pred_original = knn_original.predict(X_test_scaled)

predict_time_original = time.time() - start

acc_original = accuracy_score(y_test, pred_original)

# Step 7: KNN on PCA 95% Features

start = time.time()

knn_pca = KNeighborsClassifier(n_neighbors=5)
knn_pca.fit(X_train_95, y_train)

train_time_pca = time.time() - start

start = time.time()

pred_pca = knn_pca.predict(X_test_95)

predict_time_pca = time.time() - start

acc_pca = accuracy_score(y_test, pred_pca)

# Step 8: Compare Results
results = pd.DataFrame({
    "Model": ["Original 64 Features", "PCA 95% Variance"],
    "Accuracy": [acc_original, acc_pca],
    "Training Time": [train_time_original, train_time_pca],
    "Prediction Time": [predict_time_original, predict_time_pca]
})

print("\nKNN Performance Comparison:")
print(results.to_string(index=False))
