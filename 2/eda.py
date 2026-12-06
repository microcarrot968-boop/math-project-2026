import os
import pandas as pd
import numpy as np
import matplotlib

# Use non-interactive backend
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Step 1. Load training data
df = pd.read_csv("training.csv")
df.columns = df.columns.str.strip()

# Step 2. Create output folder
output_dir = "eda_results"
os.makedirs(output_dir, exist_ok=True)

# Step 3. Create new features
df["Temperature Range"] = df["max (temperature)"] - df["min (temperature)"]
df["Humidity Range"] = df["max (humidity)"] - df["min (humidity)"]

# Step 4. Separate normal and abnormal data
normal = df[df["label"] == 0]
abnormal = df[df["label"] == 1]

print("Total data:", len(df))
print("Normal data:", len(normal))
print("Abnormal data:", len(abnormal))

# Step 5. Select features
features = [
    "avg (temperature)",
    "max (temperature)",
    "min (temperature)",
    "avg (humidity)",
    "max (humidity)",
    "min (humidity)",
    "power",
    "Temperature Range",
    "Humidity Range"
]

# Step 6. Compare feature distributions
fig, axes = plt.subplots(3, 3, figsize=(15, 12))

for feature, ax in zip(features, axes.flatten()):
    bins = np.histogram_bin_edges(df[feature], bins=20)

    ax.hist(normal[feature], bins=bins, density=True,
            alpha=0.6, color="royalblue", label="Normal")

    ax.hist(abnormal[feature], bins=bins, density=True,
            alpha=0.6, color="tomato", label="Abnormal")

    ax.set_title(feature)
    ax.set_xlabel(feature)
    ax.set_ylabel("Density")
    ax.legend()

plt.suptitle("Feature Distributions: Normal vs Abnormal (2021)")
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "01_feature_distributions.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Step 7. Compare weather conditions and power
weather_features = [
    "avg (temperature)",
    "avg (humidity)",
    "Temperature Range",
    "Humidity Range"
]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for feature, ax in zip(weather_features, axes.flatten()):
    ax.scatter(normal[feature], normal["power"],
               color="royalblue", alpha=0.5, label="Normal")

    ax.scatter(abnormal[feature], abnormal["power"],
               color="tomato", alpha=0.8, label="Abnormal")

    ax.set_xlabel(feature)
    ax.set_ylabel("Power")
    ax.set_title(feature + " vs Power")
    ax.legend()

plt.suptitle("Weather Conditions vs Power (2021)")
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "02_weather_vs_power.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Step 8. Print output path
print("\nEDA completed.")
print("Results saved to:", os.path.abspath(output_dir))
