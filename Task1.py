import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

# Step 1: Load dataset
df = pd.read_csv(r"C:\Users\lenovo\OneDrive\Desktop\AIML Tasks\Titanic-Dataset.csv")

print(df.head())
print(df.info())

# Step 2: Handle missing values
df = df.fillna(df.mean(numeric_only=True))   # numeric -> mean
if not df.mode().empty:
    df = df.fillna(df.mode().iloc[0])        # categorical -> mode

# Step 3: Encode categorical data
df = pd.get_dummies(df, drop_first=True)
# Step 4: Normalize features
scaler = MinMaxScaler()
df[df.columns] = scaler.fit_transform(df)

# Step 5: Detect & remove outliers
for col in df.select_dtypes(include=['float', 'int']).columns:
    sns.boxplot(x=df[col])
    plt.show()
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]

print("✅ Data clean & ready for ML")