import os
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Step 1. Create output folder
os.makedirs("model_results", exist_ok=True)

# Step 2. Experimental results
feature_sets = ["Set 1", "Set 2", "Set 3"]

gaussian = {
    "Accuracy": [87, 94, 95],
    "Precision": [44, 80, 87],
    "Recall": [9, 68, 70]
}

uniform = {
    "Accuracy": [87, 87, 94],
    "Precision": [0, 0, 76],
    "Recall": [0, 0, 81]
}

# Step 3. Create comparison graphs
x = np.arange(len(feature_sets))
width = 0.35

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, metric in zip(axes, gaussian):

    bars1 = ax.bar(
        x - width / 2, gaussian[metric],
        width, label="Gaussian", color="royalblue"
    )

    bars2 = ax.bar(
        x + width / 2, uniform[metric],
        width, label="Uniform", color="tomato"
    )

    ax.set_title(metric)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(feature_sets)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax.bar_label(bars1, fmt="%d%%")
    ax.bar_label(bars2, fmt="%d%%")

# Step 4. Save graph
plt.suptitle("Gaussian vs Uniform Naive Bayes")
plt.tight_layout()

plt.savefig(
    "model_results/distribution_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Model comparison graph saved.")