import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# Manually create points near the margin (these will become support vectors)
X_margin = np.array([
    [0.9, 1.0],
    [1.0, 0.9],
    [1.1, 1.0],
    [-0.9, -1.0],
    [-1.0, -0.9]
])

y_margin = np.array([1, 1, 1, -1, -1])
X_duplicates = np.repeat([[5, 5]], 50, axis=0)
y_duplicates = np.repeat([1], 50)
X_full = np.vstack([X_margin, X_duplicates])
y_full = np.hstack([y_margin, y_duplicates])

print("Total samples:", X_full.shape[0])
svm_full = SVC(kernel="linear", C=1.0)
svm_full.fit(X_full, y_full)

print("Support vectors (full data):", len(svm_full.support_))
X_reduced = X_margin
y_reduced = y_margin

svm_reduced = SVC(kernel="linear", C=1.0)
svm_reduced.fit(X_reduced, y_reduced)

print("Support vectors (after removing duplicates):", len(svm_reduced.support_))
plt.scatter(X_full[:,0], X_full[:,1], c=y_full, alpha=0.3)
plt.scatter(
    svm_full.support_vectors_[:,0],
    svm_full.support_vectors_[:,1],
    edgecolors="black",
    s=150,
    label="Support Vectors"
)
plt.legend()
plt.title("Support Vectors are Near the Margin Only")
plt.show()
