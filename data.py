# ============================
# Import Required Libraries
# ============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================
# Load Dataset
# ============================
df = pd.read_csv("iris.csv")

print("Dataset Preview:")
print(df.head())

# ============================
# Preprocess Data
# ============================
# Drop missing values
df.dropna(inplace=True)

# Convert categorical target if necessary
if df.iloc[:, -1].dtype == 'object':
    df.iloc[:, -1] = df.iloc[:, -1].astype('category').cat.codes

# Split features (X) and target (y)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Normalize / Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ============================
# 2️⃣ Train and Evaluate KNN Classifier
# ============================
k_values = range(1, 21)
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

# Plot K vs Accuracy
plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracies, marker='o', color='teal')
plt.title("K vs Accuracy")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()

# Choose best K
best_k = k_values[np.argmax(accuracies)]
print(f"\n✅ Best K value: {best_k} with Accuracy: {max(accuracies):.4f}")

# Train final model
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train, y_train)
y_pred_best = knn_best.predict(X_test)

# ============================
# 4️⃣ Model Evaluation
# ============================
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (Best K)")
plt.show()

# ============================
# 5️⃣ Decision Boundary Visualization
# ============================
# Only visualize if 2D features (for simplicity)
if X.shape[1] == 2:
    from matplotlib.colors import ListedColormap

    X_set, y_set = X_train, y_train
    X1, X2 = np.meshgrid(
        np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
        np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01)
    )
    
    plt.contourf(
        X1, X2,
        knn_best.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
        alpha=0.75, cmap=ListedColormap(('lightcoral', 'lightgreen', 'lightblue'))
    )
    plt.scatter(X_set[:, 0], X_set[:, 1], c=y_set, s=30, edgecolor='k', cmap=ListedColormap(('red', 'green', 'blue')))
    plt.title(f"KNN Decision Boundary (k={best_k})")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()
else:
    print("\n⚠️ Skipping boundary plot since dataset has more than 2 features.")
