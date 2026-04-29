import matplotlib.pyplot as plt
import numpy as np

# ======================================
# 1. BASIC LINE PLOT
# ======================================

x = np.linspace(0, 10, 100)
y = np.sin(x)

plt.plot(x, y)
plt.title("Line Plot")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# ======================================
# 2. MULTIPLE LINES
# ======================================

y2 = np.cos(x)

plt.plot(x, y, label='sin')
plt.plot(x, y2, label='cos')
plt.legend()
plt.show()

# ======================================
# 3. SCATTER PLOT
# ======================================

x = np.random.rand(50)
y = np.random.rand(50)

plt.scatter(x, y)
plt.title("Scatter Plot")
plt.show()

# ======================================
# 4. BAR CHART
# ======================================

categories = ['A', 'B', 'C']
values = [10, 20, 15]

plt.bar(categories, values)
plt.title("Bar Chart")
plt.show()

# ======================================
# 5. HORIZONTAL BAR
# ======================================

plt.barh(categories, values)
plt.show()

# ======================================
# 6. HISTOGRAM
# ======================================

data = np.random.randn(1000)

plt.hist(data, bins=30)
plt.title("Histogram")
plt.show()

# ======================================
# 7. PIE CHART
# ======================================

sizes = [30, 40, 30]
labels = ['A', 'B', 'C']

plt.pie(sizes, labels=labels, autopct='%1.1f%%')
plt.show()

# ======================================
# 8. SUBPLOTS
# ======================================

fig, axes = plt.subplots(2, 2)

axes[0, 0].plot(x, np.sin(x))
axes[0, 1].plot(x, np.cos(x))
axes[1, 0].hist(data)
axes[1, 1].scatter(x, y)

plt.tight_layout()
plt.show()

# ======================================
# 9. CUSTOMIZATION
# ======================================

plt.plot(x, y, linestyle='--', marker='o')
plt.title("Custom Plot")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.grid(True)
plt.show()

# ======================================
# 10. COLORS & STYLES
# ======================================

plt.plot(x, y, color='red')
plt.plot(x, y2, color='green')
plt.show()

plt.style.use('ggplot')
plt.plot(x, y)
plt.show()

# ======================================
# 11. LIMITS & TICKS
# ======================================

plt.plot(x, y)
plt.xlim(0, 5)
plt.ylim(-1, 1)
plt.xticks([0, 2, 4])
plt.yticks([-1, 0, 1])
plt.show()

# ======================================
# 12. ANNOTATIONS
# ======================================

plt.plot(x, y)
plt.annotate("Peak", xy=(1.5, 1), xytext=(3, 1.2),
             arrowprops=dict(facecolor='black'))
plt.show()

# ======================================
# 13. ERROR BAR
# ======================================

y = np.sin(x)
error = 0.1 * np.random.randn(len(x))

plt.errorbar(x, y, yerr=error)
plt.show()

# ======================================
# 14. STACKED BAR
# ======================================

A = [5, 7, 8]
B = [3, 5, 6]

plt.bar(categories, A)
plt.bar(categories, B, bottom=A)
plt.show()

# ======================================
# 15. BOX PLOT
# ======================================

data = [np.random.randn(100) for _ in range(3)]

plt.boxplot(data)
plt.show()

# ======================================
# 16. VIOLIN PLOT
# ======================================

plt.violinplot(data)
plt.show()

# ======================================
# 17. HEATMAP (USING IMAGES)
# ======================================

matrix = np.random.rand(5, 5)

plt.imshow(matrix)
plt.colorbar()
plt.show()

# ======================================
# 18. 3D PLOT
# ======================================

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

x = np.random.rand(50)
y = np.random.rand(50)
z = np.random.rand(50)

ax.scatter(x, y, z)
plt.show()

# ======================================
# 19. CONTOUR PLOT
# ======================================

x = np.linspace(-3, 3, 100)
y = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x, y)
Z = np.sin(X**2 + Y**2)

plt.contour(X, Y, Z)
plt.show()

# ======================================
# 20. SAVE FIGURE
# ======================================

plt.plot(x, y)
plt.savefig("figure.png")

# ======================================
# END
# ======================================