import pandas as pd
import numpy as np

# ======================================
# 1. CREATE SERIES & DATAFRAME
# ======================================

s = pd.Series([10, 20, 30], index=['a', 'b', 'c'])

data = {
    'name': ['A', 'B', 'C'],
    'age': [20, 25, 30],
    'marks': [85, 90, 95]
}

df = pd.DataFrame(data)

# from numpy
df2 = pd.DataFrame(np.random.randint(1, 100, (5, 3)), columns=['A', 'B', 'C'])

# ======================================
# 2. BASIC INFO
# ======================================

print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.info())
print(df.describe())

# ======================================
# 3. SELECTING DATA
# ======================================

print(df['name'])          # column
print(df[['name', 'age']]) # multiple columns

print(df.loc[0])           # label-based
print(df.iloc[0])          # index-based

print(df.loc[0, 'name'])
print(df.iloc[0, 1])

# ======================================
# 4. FILTERING
# ======================================

print(df[df['age'] > 22])
print(df[(df['age'] > 20) & (df['marks'] > 85)])

# ======================================
# 5. ADD / MODIFY / DELETE
# ======================================

df['grade'] = ['B', 'A', 'A']

df['age'] = df['age'] + 1

df.drop('grade', axis=1, inplace=True)

df.rename(columns={'marks': 'score'}, inplace=True)

# ======================================
# 6. HANDLING MISSING VALUES
# ======================================

df_nan = pd.DataFrame({
    'A': [1, 2, np.nan],
    'B': [4, np.nan, 6]
})

print(df_nan.isnull())
print(df_nan.dropna())
print(df_nan.fillna(0))
print(df_nan.fillna(method='ffill'))

# ======================================
# 7. SORTING
# ======================================

print(df.sort_values(by='age', ascending=False))
print(df.sort_index())

# ======================================
# 8. GROUPBY (VERY IMPORTANT)
# ======================================

df = pd.DataFrame({
    'dept': ['IT', 'HR', 'IT', 'HR'],
    'salary': [50000, 60000, 70000, 80000]
})

group = df.groupby('dept')

print(group.mean())
print(group.sum())
print(group.count())

# ======================================
# 9. AGGREGATION
# ======================================

print(df.agg({'salary': ['min', 'max', 'mean']}))

# ======================================
# 10. MERGING / JOINING
# ======================================

df1 = pd.DataFrame({
    'id': [1, 2, 3],
    'name': ['A', 'B', 'C']
})

df2 = pd.DataFrame({
    'id': [1, 2, 4],
    'salary': [1000, 2000, 3000]
})

print(pd.merge(df1, df2, on='id', how='inner'))
print(pd.merge(df1, df2, on='id', how='left'))
print(pd.merge(df1, df2, on='id', how='outer'))

# ======================================
# 11. CONCAT
# ======================================

df3 = pd.concat([df1, df2], axis=0)
df4 = pd.concat([df1, df2], axis=1)

# ======================================
# 12. APPLY FUNCTIONS
# ======================================

df = pd.DataFrame({
    'A': [1, 2, 3],
    'B': [4, 5, 6]
})

print(df.apply(np.sum))
print(df.apply(lambda x: x * 2))

# ======================================
# 13. STRING OPERATIONS
# ======================================

df = pd.DataFrame({
    'name': ['alice', 'bob', 'charlie']
})

print(df['name'].str.upper())
print(df['name'].str.contains('a'))

# ======================================
# 14. DATE TIME
# ======================================

dates = pd.date_range('2024-01-01', periods=5)
df = pd.DataFrame({'date': dates})

df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

# ======================================
# 15. PIVOT TABLE
# ======================================

df = pd.DataFrame({
    'dept': ['IT', 'IT', 'HR'],
    'year': [2020, 2021, 2020],
    'salary': [100, 200, 150]
})

pivot = pd.pivot_table(df, values='salary', index='dept', columns='year')

# ======================================
# 16. VALUE COUNTS
# ======================================

print(df['dept'].value_counts())

# ======================================
# 17. DUPLICATES
# ======================================

df = pd.DataFrame({
    'A': [1, 2, 2, 3]
})

print(df.duplicated())
print(df.drop_duplicates())

# ======================================
# 18. INDEXING
# ======================================

df.set_index('A', inplace=True)
df.reset_index(inplace=True)

# ======================================
# 19. FILE I/O
# ======================================

df.to_csv('file.csv', index=False)
df_read = pd.read_csv('file.csv')

df.to_excel('file.xlsx', index=False)
df_excel = pd.read_excel('file.xlsx')

# ======================================
# 20. WINDOW FUNCTIONS
# ======================================

df = pd.DataFrame({'A': [1, 2, 3, 4, 5]})

print(df.rolling(window=2).mean())
print(df.expanding().mean())

# ======================================
# 21. MULTI-INDEX
# ======================================

arrays = [
    ['A', 'A', 'B'],
    [1, 2, 1]
]

multi_index = pd.MultiIndex.from_arrays(arrays)

df = pd.DataFrame({'val': [10, 20, 30]}, index=multi_index)

print(df)

# ======================================
# 22. PERFORMANCE (VECTORIZATION)
# ======================================

df = pd.DataFrame({'A': range(1000000)})

df['B'] = df['A'] * 2   # vectorized (fast)

# ======================================
# END
# ======================================