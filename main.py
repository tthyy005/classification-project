# 1. Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 2. Load dataset
data = load_iris()
X = data.data
y = data.target

# 3. Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 4. Create model
model = KNeighborsClassifier()

# 5. Train
model.fit(X_train, y_train)

# 6. Predict
y_pred = model.predict(X_test)

# 7. Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))