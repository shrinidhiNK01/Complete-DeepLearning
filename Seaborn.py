import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ======================================
# 1. LOAD BUILT-IN DATASETS
# ======================================

df = sns.load_dataset('tips')
iris = sns.load_dataset('iris')
titanic = sns.load_dataset('titanic')

print(df.head())

# ======================================
# 2. BASIC SETTINGS
# ======================================

sns.set_style("darkgrid")
sns.set_context("notebook")

# ======================================
# 3. SCATTER PLOTS
# ======================================

sns.scatterplot(x='total_bill', y='tip', data=df)
plt.show()

sns.scatterplot(x='total_bill', y='tip', hue='sex', data=df)
plt.show()

# ======================================
# 4. LINE PLOTS
# ======================================

sns.lineplot(x='size', y='total_bill', data=df)
plt.show()

# ======================================
# 5. BAR PLOTS
# ======================================

sns.barplot(x='day', y='total_bill', data=df)
plt.show()

sns.barplot(x='day', y='total_bill', hue='sex', data=df)
plt.show()

# ======================================
# 6. COUNT PLOT
# ======================================

sns.countplot(x='day', data=df)
plt.show()

sns.countplot(x='sex', hue='smoker', data=df)
plt.show()

# ======================================
# 7. HISTOGRAM
# ======================================

sns.histplot(df['total_bill'], bins=20, kde=True)
plt.show()

# ======================================
# 8. KDE PLOT
# ======================================

sns.kdeplot(df['total_bill'], fill=True)
plt.show()

# ======================================
# 9. BOX PLOT
# ======================================

sns.boxplot(x='day', y='total_bill', data=df)
plt.show()

sns.boxplot(x='day', y='total_bill', hue='sex', data=df)
plt.show()

# ======================================
# 10. VIOLIN PLOT
# ======================================

sns.violinplot(x='day', y='total_bill', data=df)
plt.show()

sns.violinplot(x='day', y='total_bill', hue='sex', split=True, data=df)
plt.show()

# ======================================
# 11. STRIP PLOT
# ======================================

sns.stripplot(x='day', y='total_bill', data=df)
plt.show()

sns.stripplot(x='day', y='total_bill', jitter=True, data=df)
plt.show()

# ======================================
# 12. SWARM PLOT
# ======================================

sns.swarmplot(x='day', y='total_bill', data=df)
plt.show()

# ======================================
# 13. PAIR PLOT (VERY IMPORTANT)
# ======================================

sns.pairplot(iris)
plt.show()

sns.pairplot(iris, hue='species')
plt.show()

# ======================================
# 14. HEATMAP
# ======================================

corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.show()

# ======================================
# 15. CLUSTER MAP
# ======================================

sns.clustermap(corr, cmap='coolwarm')
plt.show()

# ======================================
# 16. JOINT PLOT
# ======================================

sns.jointplot(x='total_bill', y='tip', data=df, kind='scatter')
sns.jointplot(x='total_bill', y='tip', data=df, kind='kde')
sns.jointplot(x='total_bill', y='tip', data=df, kind='hex')
plt.show()

# ======================================
# 17. FACET GRID
# ======================================

g = sns.FacetGrid(df, col='time', row='sex')
g.map(sns.scatterplot, 'total_bill', 'tip')
plt.show()

# ======================================
# 18. CATPLOT (ADVANCED)
# ======================================

sns.catplot(x='day', y='total_bill', kind='bar', data=df)
sns.catplot(x='day', y='total_bill', kind='box', data=df)
sns.catplot(x='day', y='total_bill', kind='violin', data=df)
plt.show()

# ======================================
# 19. REGRESSION PLOTS
# ======================================

sns.regplot(x='total_bill', y='tip', data=df)
plt.show()

sns.lmplot(x='total_bill', y='tip', data=df, hue='sex')
plt.show()

# ======================================
# 20. DISTRIBUTION PLOTS
# ======================================

sns.displot(df['total_bill'], kde=True)
plt.show()

sns.displot(data=df, x='total_bill', col='time')
plt.show()

# ======================================
# 21. STYLE CUSTOMIZATION
# ======================================

sns.set_palette("Set2")

sns.barplot(x='day', y='total_bill', data=df)
plt.title("Custom Styled Plot")
plt.xlabel("Day")
plt.ylabel("Bill")
plt.show()

# ======================================
# 22. MULTIPLE PLOTS IN ONE FIGURE
# ======================================

fig, axes = plt.subplots(2, 2)

sns.histplot(df['total_bill'], ax=axes[0, 0])
sns.boxplot(x='day', y='total_bill', data=df, ax=axes[0, 1])
sns.scatterplot(x='total_bill', y='tip', data=df, ax=axes[1, 0])
sns.countplot(x='day', data=df, ax=axes[1, 1])

plt.tight_layout()
plt.show()

# ======================================
# 23. SAVE PLOT
# ======================================

sns.barplot(x='day', y='total_bill', data=df)
plt.savefig("plot.png")

# ======================================
# END
# ======================================