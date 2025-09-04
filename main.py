# -------------------------------
# 1. Import libraries
# -------------------------------
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# -------------------------------
# 2. Load dataset (Titanic from seaborn or CSV)
# -------------------------------
# If seaborn installed, you can do: sns.load_dataset("titanic")
# Here let's use a public CSV for clarity:
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
data = pd.read_csv(url)

print("First rows of data:")
print(data.head())

# -------------------------------
# 3. Data preprocessing
# -------------------------------
# Select features
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

# Drop rows with missing values in selected features
data = data[features + ["Survived"]].dropna()

# Convert categorical variables into numeric
data = pd.get_dummies(data, columns=["Sex", "Embarked"], drop_first=True)

X = data.drop("Survived", axis=1)
y = data["Survived"]

# -------------------------------
# 4. Train/test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# -------------------------------
# 5. Build and train decision tree
# -------------------------------
clf = DecisionTreeClassifier(
    criterion="entropy",   # use "entropy" instead of gini
    max_depth=5,          # limit tree depth to prevent overfitting
    min_samples_split=10, # at least 10 samples per split
    random_state=42
)
clf.fit(X_train, y_train)

# -------------------------------
# 6. Evaluation
# -------------------------------
y_pred = clf.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# 7. Visualize tree
# -------------------------------
plt.figure(figsize=(20,10))
plot_tree(
    clf, 
    filled=True, 
    feature_names=X.columns, 
    class_names=["Not Survived", "Survived"], 
    fontsize=10
)
plt.show()
