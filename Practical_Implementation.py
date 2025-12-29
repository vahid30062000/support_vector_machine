import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# Fix random seed
np.random.seed(42)

# Feature 1: small scale (0–1)
x1 = np.random.rand(100)

# Feature 2: large scale (0–10000)
x2 = np.random.rand(100) * 10000

X = np.column_stack((x1, x2))

# Binary labels based on a true boundary
y = np.where(x1 + x2 / 10000 > 1, 1, 0)
svm_no_scale = SVC(kernel="linear", C=1.0)
svm_no_scale.fit(X, y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

svm_scaled = SVC(kernel="linear", C=1.0)
svm_scaled.fit(X_scaled, y)

def plot_boundary(X, y, model, title):
    xx, yy = np.meshgrid(
        np.linspace(X[:,0].min(), X[:,0].max(), 300),
        np.linspace(X[:,1].min(), X[:,1].max(), 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:,0], X[:,1], c=y, edgecolors="k")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(title)
    plt.show()

plot_boundary(X, y, svm_no_scale, "SVM WITHOUT Feature Scaling")

plot_boundary(X_scaled, y, svm_scaled, "SVM WITH Feature Scaling")