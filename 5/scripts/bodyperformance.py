import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
import seaborn as sb

df = pd.read_csv('5\data\bp.csv')
print(df.info())

num_cols = df.select_dtypes(include=[np.number]).columns
text_cols = df.select_dtypes(include=['object']).columns

imputer = SimpleImputer(strategy='mean')
df[num_cols] = imputer.fit_transform(df[num_cols])
cat_imputer = SimpleImputer(strategy='most_frequent')
df[text_cols] = cat_imputer.fit_transform(df[text_cols])

for col in text_cols:
    df[col] = df[col].astype('category').cat.codes

duplicated_rows = df[df.duplicated()]
print('duplicated rows:', duplicated_rows.shape[0])
duplicated_cols = df.columns[df.columns.duplicated()]
print("duplicated_columns:", duplicated_cols.shape[0])

z_score = np.abs(stats.zscore(df.select_dtypes(include=[np.number])))
threshold = 3
df = df[(z_score < threshold).all(axis=1)]

scaler = MinMaxScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])
df.to_csv('bp2.csv')

test_feature = df['diastolic']
mu = test_feature.mean()
sigma = test_feature.std()
pdf_values = norm.pdf(test_feature, mu, sigma)

plt.figure(figsize=(8,5))
plt.plot(df['diastolic'], pdf_values, linewidth = 2, label = 'Normal dist.')

for i in range(1,4):
    plt.axvline(mu + i*sigma, color = 'red', linestyle = '--', linewidth = 1)
    plt.axvline(mu - i*sigma, color = 'red', linestyle = '--', linewidth = 1)

plt.title('normal distro', fontsize = 14)
plt.xlabel('Diastolic')
plt.ylabel('Probability density')
plt.legend()
plt.grid(True)
plt.show()

skew_values = df.select_dtypes(include= ['float', 'int']).skew()

plt.figure(figsize=(10,6))
skew_values.plot(kind = 'barh', color='teal')
plt.title('skewness of numeric columns')
plt.xlabel('skewness val.')
plt.ylabel('Columns')
plt.axvline(0 , color='black', linewidth=1)
plt.tight_layout()
plt.show()

numeric_vals = df.select_dtypes(include = ['float', 'int'])

plt.figure(figsize=(12,6))
sb.boxplot(data = numeric_vals, orient= 'h')
plt.title("outlier's box plot")
plt.tight_layout()
plt.show()




