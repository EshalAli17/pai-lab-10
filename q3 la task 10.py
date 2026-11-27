
# Import libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Step 1: Generate Customer Data
X, _ = make_blobs(
    n_samples=200,
    centers=[[25, 20], [25, 80], [55, 50], [85, 20], [85, 80]],
    cluster_std=6,
    random_state=3
)

# Step 2: Apply Elbow Method
inertia = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X)

    inertia.append(model.inertia_)

# Plot Elbow Graph
plt.plot(range(1, 11), inertia, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(range(1, 11))
plt.grid(True)
plt.show()

# Step 3: Choose Best K
best_k = 5
print("Best K:", best_k)

# Step 4: Apply K-Means
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X)

centroids = kmeans.cluster_centers_

# Step 5: Plot Clusters
plt.scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap='rainbow',
    s=40
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker='X',
    s=200,
    color='black',
    label='Centroids'
)

plt.xlabel("Annual Income (Thousands)")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")
plt.legend()
plt.show()

# Step 6: Print Cluster Information
print("\nCustomer Information:")

for i in range(best_k):

    count = np.sum(labels == i)

    print("\nCluster:", i)
    print("Number of Customers:", count)
    print("Centroid:", centroids[i])

    income = centroids[i][0]
    spending = centroids[i][1]

    # Step 7: Assign Business Names
    if income < 40 and spending < 40:
        name = "Low Income - Low Spending"

    elif income < 40 and spending >= 40:
        name = "Low Income - High Spending"

    elif income >= 70 and spending < 40:
        name = "High Income - Low Spending"

    elif income >= 70 and spending >= 40:
        name = "High Income - High Spending"

    else:
        name = "Average Income - Average Spending"

    print("Business Name:", name)
