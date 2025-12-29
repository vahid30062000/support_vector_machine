import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.svm import SVC

# Create ring-shaped (non-linearly separable) data
X, y = make_circles(
    n_samples=300,
    factor=0.4,   
    noise=0.05,
    random_state=42
)

# Plot data
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.title("Ring-shaped dataset")
plt.xlabel("x1")
plt.ylabel("x2")
plt.show()

linear_svm = SVC(kernel="linear")
linear_svm.fit(X, y)

# Plot decision boundary
def plot_boundary(model, X, y, title):
    xx, yy = np.meshgrid(
        np.linspace(X[:,0].min()-1, X[:,0].max()+1, 300),
        np.linspace(X[:,1].min()-1, X[:,1].max()+1, 300)
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:,0], X[:,1], c=y)
    plt.title(title)
    plt.show()

plot_boundary(linear_svm, X, y, "Linear SVM (Cannot Separate Rings)")


# RBF SVM
rbf_svm = SVC(kernel="rbf", gamma="scale", C=1.0)
rbf_svm.fit(X, y)

plot_boundary(rbf_svm, X, y, "RBF Kernel SVM (Perfect Ring Separation)")
