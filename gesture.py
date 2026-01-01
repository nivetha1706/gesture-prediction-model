# Task-04: Hand Gesture Recognition (Model without dataset)
# Simulated gesture feature dataset

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# Sample gesture features: [Finger Spread, Palm Width, Hand Angle]
# Simulating gestures: 0 = Fist, 1 = Open Hand, 2 = Thumbs Up, 3 = Peace Sign

X = np.array([
    [0.2,  5.0, 10], [0.3, 4.8, 12], [0.1, 4.9, 15],   # Fist
    [1.0,  8.0, 30], [1.2, 8.5, 28], [1.1, 8.2, 32],   # Open Hand
    [0.5,  6.0, 60], [0.6, 6.2, 65], [0.7, 6.1, 63],   # Thumbs Up
    [0.9,  7.0, 80], [1.0, 7.1, 82], [0.95, 6.8, 79]   # Peace Sign
])

y = np.array([
    0, 0, 0,    # Fist
    1, 1, 1,    # Open Hand
    2, 2, 2,    # Thumbs Up
    3, 3, 3     # Peace Sign
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# KNN Model for Gesture Classification
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Predictions & Evaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Test a new gesture sample
test_gesture = np.array([[0.5, 6.1, 62]])
gesture_label = model.predict(test_gesture)[0]

classes = ["Fist", "Open Hand", "Thumbs Up", "Peace Sign"]
print("\nPredicted Gesture:", classes[gesture_label])
