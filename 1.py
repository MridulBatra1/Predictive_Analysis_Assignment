import pandas as pd;
import numpy as np;
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("C:/Users/hp/Downloads/Creditcard_data.csv")

legit_data = df[df['Class'] == 0]
fraud_data = df[df['Class'] == 1]

target_count = len(legit_data)

fraud_oversampled = fraud_data.sample(n = target_count, replace=True, random_state=42)

balanced_df = pd.concat([legit_data, fraud_oversampled], axis=0)
balanced_df = balanced_df.sample(frac=1, random_state=42)

#Sampling

# 1. Simple Random Sampling
sample1 = balanced_df.sample(frac=0.7, random_state=42)

# 2. Systematic Sampling
k = 2
sample2 = balanced_df.iloc[::k]

# 3.Stratified Sampling
sample3 = balanced_df.groupby('Class', group_keys=False).apply(lambda x: x.sample(frac=0.7, random_state=42))

# 4. Cluster Sampling
np.random.seed(42)
num_clusters = 20
balanced_df['Cluster'] = np.random.randint(0, num_clusters, size=len(balanced_df))
selected_clusters = np.random.choice(range(num_clusters), size=int(num_clusters * 0.5), replace=False)
sample4 = balanced_df[balanced_df['Cluster'].isin(selected_clusters)].drop(columns=['Cluster'])
balanced_df = balanced_df.drop(columns=['Cluster'])

# 5. Bootstrap Sampling
sample5 = balanced_df.sample(frac=0.7, replace=True, random_state=42)

# Samples 
samples = {
    "Simple Random": sample1,
    "Systematic":    sample2,
    "Stratified":    sample3,
    "Cluster":       sample4,
    "Bootstrap":     sample5
}

#Models
models = {
    "Logistic Reg": LogisticRegression(max_iter=3000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM":           make_pipeline(StandardScaler(), SVC()),
    "KNN":           make_pipeline(StandardScaler(), KNeighborsClassifier())
}

results = {model_name: {} for model_name in models.keys()}

for sample_name, sample_df in samples.items():
    print(f"Processing {sample_name}...")
    X = sample_df.drop(columns=['Class'])
    y = sample_df['Class']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        results[model_name][sample_name] = acc

#Results
print("\nFinal Accuracy Table:")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

final_table = pd.DataFrame(results).T
print(final_table)
