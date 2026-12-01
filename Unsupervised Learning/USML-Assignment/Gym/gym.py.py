
# Gym Hierarchical & Divisive Clustering Lab
# Required packages:
# pip install numpy pandas matplotlib scipy scikit-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import (
    linkage, dendrogram, fcluster
)
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# =====================================================
# TASK 1: Generate 60 Gym Members
# =====================================================

np.random.seed(42)

gym_types = {
    "Casual": {
        "visits": (2, 0.4),
        "minutes": (40, 6),
        "fee": (900, 100),
        "age": (42, 5)
    },
    "Regular": {
        "visits": (4, 0.5),
        "minutes": (60, 7),
        "fee": (1500, 100),
        "age": (32, 5)
    },
    "Enthusiast": {
        "visits": (6, 0.5),
        "minutes": (90, 8),
        "fee": (2300, 120),
        "age": (25, 4)
    },
    "Premium": {
        "visits": (5, 0.5),
        "minutes": (75, 7),
        "fee": (3500, 150),
        "age": (38, 5)
    }
}

members = []

for member_type, values in gym_types.items():
    for _ in range(15):
        members.append({
            "hidden_type": member_type,
            "visits_per_week": int(np.clip(
                round(np.random.normal(*values["visits"])), 1, 7
            )),
            "session_minutes": int(np.clip(
                round(np.random.normal(*values["minutes"])), 20, 120
            )),
            "monthly_fee_inr": int(max(
                300, round(np.random.normal(*values["fee"]))
            )),
            "age": int(np.clip(
                round(np.random.normal(*values["age"])), 18, 65
            ))
        })

df = pd.DataFrame(members)

df.to_csv("gym_members.csv", index=False)

print("Gym Members Dataset:")
print(df.head())
print("\nDataset Shape:", df.shape)

# Standardization
features = [
    "visits_per_week",
    "session_minutes",
    "monthly_fee_inr",
    "age"
]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# Ward linkage
Z = linkage(X_scaled, method="ward")

# Dendrogram
plt.figure(figsize=(14, 6))
dendrogram(Z)
plt.title("Gym Members - Ward Dendrogram")
plt.xlabel("Gym Members")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig("gym_dendrogram.png", dpi=150)
plt.show()

# Last 7 merge heights
last_7 = Z[-7:, 2]
gaps = np.diff(last_7)

print("\nLast 7 Merge Heights:")
print(np.round(last_7, 3))

print("\nGaps between merge heights:")
print(np.round(gaps, 3))

largest_gap_index = np.argmax(gaps)
suggested_clusters = 6 - largest_gap_index

print("\nLargest Gap:", round(gaps[largest_gap_index], 3))
print("Suggested Cluster Count:", suggested_clusters)


# =====================================================
# TASK 2: Select Threshold for 3-5 Clusters
# =====================================================

# Gap indices 1, 2, 3 correspond to 5, 4, 3 clusters.
eligible_indices = [1, 2, 3]

best_index = max(
    eligible_indices,
    key=lambda i: gaps[i]
)

lower_height = last_7[best_index]
upper_height = last_7[best_index + 1]

t = (lower_height + upper_height) / 2

cut_labels = fcluster(
    Z,
    t=t,
    criterion="distance"
)

df["cut_cluster"] = cut_labels

cluster_sizes = df["cut_cluster"].value_counts().sort_index()

print("\nSelected Threshold:", round(t, 3))
print("Number of Clusters:", df["cut_cluster"].nunique())
print("\nCluster Sizes:")
print(cluster_sizes)

# Dendrogram with cut line
plt.figure(figsize=(14, 6))
dendrogram(Z, color_threshold=t)

plt.axhline(
    y=t,
    color="red",
    linestyle="--",
    label=f"Cut Threshold = {t:.2f}"
)

plt.title("Gym Dendrogram - Selected Cut")
plt.xlabel("Gym Members")
plt.ylabel("Distance")
plt.legend()
plt.tight_layout()
plt.savefig("gym_cut.png", dpi=150)
plt.show()

df.to_csv("gym_cut_clusters.csv", index=False)


# =====================================================
# TASK 3: Compare Single, Complete and Ward Linkage
# =====================================================

linkage_methods = ["single", "complete", "ward"]

linkage_results = {}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, method in zip(axes, linkage_methods):

    Z_method = linkage(X_scaled, method=method)
    linkage_results[method] = Z_method

    dendrogram(
        Z_method,
        ax=ax,
        no_labels=True
    )

    ax.set_title(f"{method.capitalize()} Linkage")
    ax.set_xlabel("Members")
    ax.set_ylabel("Distance")

plt.tight_layout()
plt.savefig("gym_linkage_compare.png", dpi=150)
plt.show()

print("\n4-Cluster Sizes for Each Linkage:")

for method, Z_method in linkage_results.items():

    threshold = (
        Z_method[-4, 2] + Z_method[-3, 2]
    ) / 2

    labels = fcluster(
        Z_method,
        t=threshold,
        criterion="distance"
    )

    sizes = pd.Series(labels).value_counts().sort_index()

    print(f"\n{method.upper()} Linkage")
    print("Threshold:", round(threshold, 3))
    print("Cluster Sizes:")
    print(sizes)


# =====================================================
# TASK 4: Divisive Clustering Using KMeans
# =====================================================

# Ward clustering with exactly 4 clusters
ward_threshold = (
    Z[-4, 2] + Z[-3, 2]
) / 2

ward_labels = fcluster(
    Z,
    t=ward_threshold,
    criterion="distance"
)

# Start with all members in one cluster
clusters = {
    0: np.arange(len(X_scaled))
}

next_cluster_id = 1

print("\nDivisive Clustering Splits:")

while len(clusters) < 4:

    # Calculate inertia for every current cluster
    inertias = {}

    for cluster_id, indices in clusters.items():

        cluster_data = X_scaled[indices]

        center = cluster_data.mean(axis=0)

        inertia = np.sum(
            (cluster_data - center) ** 2
        )

        inertias[cluster_id] = inertia

    # Find cluster with highest inertia
    split_id = max(inertias, key=inertias.get)

    indices = clusters.pop(split_id)

    cluster_data = X_scaled[indices]

    # Split selected cluster into two
    kmeans = KMeans(
        n_clusters=2,
        n_init=10,
        random_state=42
    )

    child_labels = kmeans.fit_predict(cluster_data)

    child_1 = indices[child_labels == 0]
    child_2 = indices[child_labels == 1]

    clusters[next_cluster_id] = child_1
    clusters[next_cluster_id + 1] = child_2

    print(
        f"Split Cluster {split_id}: "
        f"Child 1 = {len(child_1)}, "
        f"Child 2 = {len(child_2)}"
    )

    next_cluster_id += 2


# Assign final divisive labels
divisive_labels = np.zeros(len(df), dtype=int)

for cluster_id, indices in clusters.items():
    divisive_labels[indices] = cluster_id + 1

df["divisive_cluster"] = divisive_labels
df["ward_cluster_4"] = ward_labels

# Compare Ward and Divisive clustering
print("\nWard vs Divisive Cluster Comparison:")

comparison = pd.crosstab(
    df["ward_cluster_4"],
    df["divisive_cluster"]
)

print(comparison)

# Save final dataset
df.to_csv("gym_divisive.csv", index=False)


# =====================================================
# FINAL OUTPUT SUMMARY
# =====================================================

print("\nAll Tasks Completed Successfully!")

print("\nGenerated Files:")
output_files = [
    "gym_members.csv",
    "gym_dendrogram.png",
    "gym_cut.png",
    "gym_cut_clusters.csv",
    "gym_linkage_compare.png",
    "gym_divisive.csv"
]

for file in output_files:
    print("-", file)
