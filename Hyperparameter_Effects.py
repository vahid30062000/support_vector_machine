import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.datasets import make_classification

# Create simple linearly separable data
X, y = make_classification(
    n_samples=100,
    n_features=2,
    n_redundant=0,
    n_clusters_per_class=1,
    class_sep=2.0,
    random_state=42
)

# Convert labels from {0,1} to {-1,+1}
y = np.where(y == 0, -1, 1)

plt.scatter(X[:, 0], X[:, 1], c=y)
plt.title("Linearly separable data")
plt.show()

svm_c1 = SVC(kernel="linear", C=1.0)
svm_c1.fit(X, y)

w1 = svm_c1.coef_[0]
margin_c1 = 2 / np.linalg.norm(w1)

print("C = 1.0")
print("Margin width:", round(margin_c1, 3))
print("Number of support vectors:", len(svm_c1.support_))

svm_c100 = SVC(kernel="linear", C=100.0)
svm_c100.fit(X, y)

w100 = svm_c100.coef_[0]
margin_c100 = 2 / np.linalg.norm(w100)

print("\nC = 100.0")
print("Margin width:", round(margin_c100, 3))
print("Number of support vectors:", len(svm_c100.support_))

def plot_svm(model, X, y, title):
    w = model.coef_[0]
    b = model.intercept_[0]

    xx = np.linspace(X[:, 0].min()-1, X[:, 0].max()+1)
    yy = -(w[0] * xx + b) / w[1]

    # Margin lines
    margin = 1 / np.linalg.norm(w)
    yy_down = yy - margin
    yy_up = yy + margin

    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.plot(xx, yy, 'k-')
    plt.plot(xx, yy_up, 'k--')
    plt.plot(xx, yy_down, 'k--')
    plt.title(title)
    plt.show()

plot_svm(svm_c1, X, y, "Linear SVM (C = 1.0) – Wider Margin")
plot_svm(svm_c100, X, y, "Linear SVM (C = 100) – Narrower Margin")
