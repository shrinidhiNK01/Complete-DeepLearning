import numpy as np
import matplotlib.pyplot as plt

# ==============================
# 1. CREATE ARRAYS
# ==============================

a = np.array([1, 2, 3])
b = np.array([[1, 2], [3, 4]])

zeros = np.zeros((2, 3))
ones = np.ones((3, 3))
identity = np.eye(3)
range_arr = np.arange(0, 10, 2)
linspace_arr = np.linspace(0, 1, 5)
random_arr = np.random.rand(2, 3)
rand_int = np.random.randint(1, 10, (3, 3))

# ==============================
# 2. ATTRIBUTES
# ==============================

print(a.ndim)      # dimensions
print(a.shape)     # shape
print(a.size)      # total elements
print(a.dtype)     # datatype
print(a.itemsize)  # size of each element

# ==============================
# 3. LIST VS NUMPY (speed + ops)
# ==============================

list1 = [1, 2, 3]
list2 = [4, 5, 6]

# list concat
print(list1 + list2)

# numpy vector addition
print(np.array(list1) + np.array(list2))

# ==============================
# 4. INDEXING & SLICING
# ==============================

arr = np.array([10, 20, 30, 40, 50])
print(arr[0])
print(arr[-1])
print(arr[1:4])

mat = np.array([[1, 2, 3], [4, 5, 6]])
print(mat[0, 1])
print(mat[:, 1])
print(mat[0, :])

# ==============================
# 5. ITERATION
# ==============================

for x in arr:
    print(x)

for row in mat:
    print(row)

for x in np.nditer(mat):
    print(x)

# ==============================
# 6. OPERATIONS
# ==============================

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(a + b)
print(a - b)
print(a * b)
print(a / b)
print(np.dot(a, b))

# ==============================
# 7. RESHAPING
# ==============================

arr = np.arange(12)
reshaped = arr.reshape(3, 4)
print(reshaped)

flattened = reshaped.flatten()
print(flattened)

# ==============================
# 8. FANCY INDEXING
# ==============================

arr = np.array([10, 20, 30, 40, 50])
indices = [0, 2, 4]
print(arr[indices])

# ==============================
# 9. BOOLEAN INDEXING
# ==============================

arr = np.array([10, 20, 30, 40, 50])
print(arr[arr > 25])

# ==============================
# 10. BROADCASTING
# ==============================

a = np.array([1, 2, 3])
b = 5

print(a + b)

mat = np.array([[1, 2, 3], [4, 5, 6]])
vec = np.array([10, 20, 30])

print(mat + vec)

# ==============================
# 11. PLOTTING
# ==============================

x = np.linspace(0, 10, 100)
y = np.sin(x)

plt.plot(x, y)
plt.title("Sine Wave")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# ==============================
# 12. IMPORTANT FUNCTIONS
# ==============================

arr = np.array([1, 2, 3, 4, 5])

print(np.sum(arr))
print(np.mean(arr))
print(np.std(arr))
print(np.min(arr))
print(np.max(arr))
print(np.argmax(arr))
print(np.argmin(arr))

# sorting
unsorted = np.array([3, 1, 5, 2])
print(np.sort(unsorted))

# unique
dup = np.array([1, 2, 2, 3, 3, 3])
print(np.unique(dup))

# ==============================
# 13. MATRIX OPERATIONS
# ==============================

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print(np.dot(A, B))
print(A @ B)
print(np.transpose(A))

# inverse (square matrix only)
print(np.linalg.inv(A))

# determinant
print(np.linalg.det(A))

# ==============================
# 14. RANDOM FUNCTIONS
# ==============================

print(np.random.rand(2, 2))
print(np.random.randn(2, 2))
print(np.random.randint(1, 100, (3, 3)))

# ==============================
# 15. STACKING & SPLITTING
# ==============================

a = np.array([1, 2])
b = np.array([3, 4])

print(np.vstack((a, b)))
print(np.hstack((a, b)))

arr = np.array([1, 2, 3, 4, 5, 6])
print(np.split(arr, 3))

# ==============================
# 16. COPY VS VIEW
# ==============================

a = np.array([1, 2, 3])
b = a.view()
c = a.copy()

a[0] = 100

print(b)  # changes
print(c)  # no change