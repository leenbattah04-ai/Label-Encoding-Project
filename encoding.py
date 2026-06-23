import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load breast cancer dataset
cancer_data = pd.read_csv('data.csv')

print(cancer_data.head())
print(cancer_data['diagnosis'].value_counts())

# Encode diagnosis column
le = LabelEncoder()
cancer_data['target'] = le.fit_transform(cancer_data['diagnosis'])

print(cancer_data[['diagnosis', 'target']].head())
print("Mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# Load iris dataset
iris_data = pd.read_csv('iris_data.csv')

print(iris_data.head())
print(iris_data['Species'].value_counts())

# Encode species column
le2 = LabelEncoder()
iris_data['target'] = le2.fit_transform(iris_data['Species'])

print(iris_data[['Species', 'target']].head())
print("Mapping:", dict(zip(le2.classes_, le2.transform(le2.classes_))))