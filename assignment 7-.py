#import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#load datasets
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
df = iris.frame

#show first 5 rows
print("first 5 rows:")
print(df.head())

#check datasets information
print("\nDataset info:")
print(df.info())

#check missing values
print("\nMissing values:")
print(df.isnull().sum())

#drop rows with missing values
df = df.dropna()

#compute
print("\nSummary statistics:")
print(df.describe())

#groupings
grouped = df.groupby("target").mean()
print("\nAverage value per species:")
print(grouped)

#line chart
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="sepal length")
plt.title("sepal length trend over samples")
plt.xlabel("sample index")
plt.ylabel("sepal length (cm)")
plt.legend()
plt.show()

#bar chart
plt.figure(figsize=(8,5))
sns.barplot(x="target", y="sepal length (cm)", data=df, estimator="mean", errorbar=None)
plt.title("average sepal length per species")
plt.xlabel("species")
plt.ylabel("average sepal length (cm)")
plt.show()

#histogram
plt.figure(figsize=(8,5))
plt.hist(df["petal length (cm)"], bins=15, edgecolor="black")
plt.title("distribution of petal lengths")
plt.xlabel("petal length (cm)")
plt.ylabel("frequency")
plt.show()

#scatter plot
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df, palette="deep")
plt.title("sepal length vs petal length")
plt.xlabel("sepal length (cm)")
plt.ylabel("petal length (cm)")
plt.legend(title="species")
plt.show()


#observations summary
#the iris dataset contains 150 samples and 5 columns
#there are no missing values
#the avarege sepal length is 5.8cm, it ranges from 4.3cm to 7.9cm
#the petal length ranges from 1cm to 6.9cm, it can be useful in diffrentiating species
#setosa has the smallest petals, virginica has the largest petal and versicolor is in the middle













