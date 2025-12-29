import numpy as np

# Given values
w = np.array([0.5, -1.2])
b = -0.3
x = np.array([4, 3])

# Decision function
decision_value = np.dot(w, x) + b

# Predicted class
predicted_class = "Positive class" if decision_value > 0 else "Negative class"

print("Decision function value:", decision_value)
print("Predicted class:", predicted_class)
