import pandas as pd
df = pd.read_csv(r"C:\Users\LENKA MADHAVI\Desktop\movie project\IMDB-Movie-Data.csv")
"""
print("Columns in the dataset")
print(df.columns)

#STEP 1

#PRINTING FIRST 5 ROWS OF DATASET
print("printing first 5 rows of the data set")
print(df.head()) #df.head(10) first 10 rows,df.tail() last 5 rows
#PRINTING NUMBER OF ROWS AND COLUMNS
print("\nNumber of rows and columns:")
print(df.shape)
#EXAMINING DATA TYPES
print("data types examining")
print(df.dtypes)
#IDENTIFYING MISSING VALUES THAT MAY NEED CLEANING
print("\nMissing values in the each column:")
print(df.isnull().sum())


#STEP 2
#filtering the columns
columns_to_keep=['Genre',"Director","Actors","Year","Runtime (Minutes)",'Rating','Votes','Revenue (Millions)','Metascore']
df = df[columns_to_keep]
print("columns are filtering")
print(df.columns)
#Drops rows with more than 3 missing values
#suffix na means not available
df = df.dropna(thresh=len(df.columns)-3)
#Filling numerical columns
df['Revenue (Millions)'] = df['Revenue (Millions)'].fillna(df['Revenue (Millions)'].mean())
#Filling categorical columns
df['Genre'] = df['Genre'].fillna("Unknown")
df['Director'] = df['Director'].fillna("Unknown")
df['Actors'] = df['Actors'].fillna("Unknown")
#Verifying cleaned data
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("\nDataset after cleaning:")
print(df.head())


#STEP 3
#creating a new column 'Label'
df['Label'] = df['Rating'].apply(lambda x: 1 if x>=7 else 0)
print(df[['Rating','Label']].head(10))
#printing high and low rated movies
print("\nNumber of high rated movies:",df['Label'].sum())
print("\nNumber of low rated movies:",len(df)-df['Label'].sum())


#STEP 4
"""FEATURE ENGINEERING:choose the columns that the model can use,convert text to numbers if needed,
and make it ready for training"""
#numeric column features
X = df[['Runtime (Minutes)','Votes','Revenue (Millions)','Metascore']]
#Target Variable
Y = df['Label']
print("\nFeatures sample:")
print(X.head())
print("\nTarget sample:")
print(Y.head())
"""


import matplotlib.pyplot as plt

plt.scatter(df['Votes'], df['Rating'])
plt.xlabel("Votes")
plt.ylabel("Rating")
plt.title("Rating vs Votes")
plt.show()












