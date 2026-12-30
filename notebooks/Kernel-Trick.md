# The Kernel Method (Kernel Trick)

<div class="langswitch langswitch-ltr">
  <strong>English</strong> · <a href="#lang-fa">فارسی</a>
</div>

## 1. Introduction

Many machine learning algorithms, including linear regression, logistic regression, Principal Component Analysis (PCA), and linear classifiers (like the Perceptron or linear Support Vector Machines), rely on linear relationships between data points. These algorithms perform well when the data is linearly separable or can be adequately modeled by linear functions. However, many real-world problems involve complex, non-linear data structures that linear models cannot capture effectively.

The **Kernel Method** (often called the **Kernel Trick**) provides a powerful way to apply linear algorithms to non-linear data. The core idea is to map the data into a higher-dimensional **feature space** ($\mathcal{F}$) where the data becomes linearly separable or easier to model linearly. The "trick" is that this mapping can be done *implicitly* using a **kernel function**, without ever needing to explicitly compute the coordinates of the data points in the high-dimensional (and potentially infinite-dimensional) feature space. This avoids the computational burden associated with explicit mapping.

> **Note:** Kernel trick, which is also known as *[kernel method](https://en.wikipedia.org/wiki/Kernel_method)* or *kernel machines* are a class of algorithms for pattern analysis, where involve using linear classifiers to solve nonlinear problems. These methods are different from *[kernelization](https://en.wikipedia.org/wiki/Kernelization)*, that is a technique for designing efficient algorithms that achieve their efficiency by a preprocessing stage in which inputs to the algorithm are replaced by a smaller input, called a "kernel".

## 2. Limitations of Linear Models

Consider a binary classification problem. A linear model attempts to find a **hyperplane** to separate the data points belonging to different classes.
*   In 2D space, a hyperplane is a line ($\mathbf{w}^T\mathbf{x} + b = w_1 x_1 + w_2 x_2 + b = 0$).
*   In 3D space, a hyperplane is a plane ($w_1 x_1 + w_2 x_2 + w_3 x_3 + b = 0$).
*   In a $p$-dimensional space, a hyperplane is a $(p-1)$-dimensional subspace.

If such a separating hyperplane exists, the data is called **linearly separable**. However, if the data has a non-linear structure, like the classic XOR problem or concentric circles, no single hyperplane can correctly separate the classes in the original input space.

## 3. Feature Mapping

To handle non-linear data, we can transform the data into a new, higher-dimensional feature space where it might become linearly separable. This is done using a **mapping function**, denoted by $\phi$:

$$ \phi: \mathcal{X} \to \mathcal{F} $$

*   $\mathcal{X}$: The original input space (e.g., $\mathbb{R}^p$).
*   $\mathcal{F}$: The feature space, usually of much higher dimension than $\mathcal{X}$ (e.g., $\mathbb{R}^d$ where $d \gg p$, or even infinite-dimensional).

## 4. The Kernel Trick

The power of the kernel method lies in the observation that many linear algorithms can be formulated such that they only require **dot products** between data points ($\mathbf{x}_i^T \mathbf{x}_j$). Examples include the Perceptron (in its dual form), Logistic Regression (dual form), PCA, and Support Vector Machines.

If we use a feature map $\phi$, these algorithms would need to compute dot products in the high-dimensional feature space: $\phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j)$. Calculating $\phi(\mathbf{x})$ explicitly can be computationally very expensive, especially if $\mathcal{F}$ has extremely high or infinite dimensions.

The **kernel trick** avoids this explicit computation. We define a **kernel function** $K$ that computes the dot product in the feature space directly from the original input vectors:

$$ K(\mathbf{x}, \mathbf{z}) = \phi(\mathbf{x})^T \phi(\mathbf{z}) $$

If we can find a function $K$ that computes this dot product efficiently *without* first computing $\phi(\mathbf{x})$ and $\phi(\mathbf{z})$, we can use it in our linear algorithm. We simply replace every occurrence of the dot product $\mathbf{x}_i^T \mathbf{x}_j$ with the kernel function evaluation $K(\mathbf{x}_i, \mathbf{x}_j)$.

This allows us to effectively operate in the high-dimensional feature space $\mathcal{F}$ while only doing computations in the original input space $\mathcal{X}$.

*   The dot product $\phi(\mathbf{x}_i) \cdot \phi(\mathbf{x}_j)$ measures the similarity between points $\mathbf{x}_i$ and $\mathbf{x}_j$ in the feature space $\mathcal{H}$.
*   Therefore, a kernel function $k(\mathbf{x}_i, \mathbf{x}_j)$ can be thought of as a **generalized similarity measure** between points in the original space, implicitly corresponding to a dot product in some (potentially high-dimensional or even infinite-dimensional) feature space.
*   The feature space $\mathcal{H}$ is formally known as a [Reproducing Kernel Hilbert Space (RKHS)](https://en.wikipedia.org/wiki/Reproducing_kernel_Hilbert_space).

![](img/RKHS.png)

Illustration depicting the mapping $\phi$ and the kernel function $k$.

## 5. Algorithms Using Kernels

Any algorithm that can be expressed solely in terms of dot products between input samples can potentially be "kernelized".

*   **Linear Classifiers:** Algorithms like the Perceptron or Logistic Regression (when expressed in their dual forms) rely on dot products. By replacing the standard dot product $\mathbf{x}_i^T \mathbf{x}_j$ with $K(\mathbf{x}_i, \mathbf{x}_j)$, these algorithms implicitly operate in the feature space $\mathcal{F}$. While they find a *linear* separator (hyperplane) in $\mathcal{F}$, this separator corresponds to a *non-linear* decision boundary in the original input space $\mathcal{X}$.
*   **Kernel PCA:** Principal Component Analysis (PCA) finds principal components by analyzing the eigenvectors of the covariance matrix, which can be computed from dot products. Kernel PCA performs PCA in the feature space $\mathcal{F}$ defined by the kernel $K$, allowing it to find non-linear structures in the data. See [Kernel PCA](Kernel-PCA.ipynb) for the derivation and a worked example.
*   **Kernel LDA:** Fisher's Linear Discriminant Analysis can also be expressed using feature-space inner products. Kernel LDA uses class labels and within-class scatter to find nonlinear discriminant directions. See [Kernel LDA](Kernel-LDA.ipynb) for the dual derivation and a worked example.
*   **Support Vector Machines (SVM):**  SVMs are perhaps the most famous example of kernelized algorithms. They find an optimal separating hyperplane, and the kernel trick allows them to find complex, non-linear decision boundaries efficiently.
*   **Other Examples:** Gaussian Processes, Ridge Regression (Kernel Ridge Regression), clustering algorithms (like Spectral Clustering) can also leverage kernels.

## 6. Common Kernel Functions

Several standard kernel functions exist, each corresponding to a different feature map $\phi$.

*   **Linear Kernel:**

    $$ K(\mathbf{x}, \mathbf{z}) = \mathbf{x}^T \mathbf{z} $$

    This is the standard dot product. The feature map is simply the identity: $\phi(\mathbf{x}) = \mathbf{x}$. Using this kernel recovers the original linear algorithm.

*   **Polynomial Kernel:**

    $$ K(\mathbf{x}, \mathbf{z}) = (\gamma \mathbf{x}^T \mathbf{z} + c)^d $$

    Here, $\gamma$, $c \ge 0$, and $d$ (the degree) are hyperparameters. This kernel corresponds to a feature space containing polynomial combinations of the original features up to degree $d$. For example, if $\mathcal{X} = \mathbb{R}^2$, $\gamma=1, c=0, d=2$, then 
    
    $$K(\mathbf{x}, \mathbf{z}) = (\mathbf{x}^T \mathbf{z})^2 = (x_1 z_1 + x_2 z_2)^2 = x_1^2 z_1^2 + x_2^2 z_2^2 + 2 x_1 x_2 z_1 z_2$$
    
     This corresponds to the feature map $\phi(\mathbf{x}) = (x_1^2, x_2^2, \sqrt{2} x_1 x_2)$, since $\phi(\mathbf{x})^T \phi(\mathbf{z}) = x_1^2 z_1^2 + x_2^2 z_2^2 + 2 x_1 x_2 z_1 z_2$.

*   **Gaussian Kernel (Radial Basis Function - RBF):**

    $$ K(\mathbf{x}, \mathbf{z}) = \exp\left(-\frac{\|\mathbf{x} - \mathbf{z}\|^2}{2\sigma^2}\right) = \exp(-\gamma \|\mathbf{x} - \mathbf{z}\|^2) $$

    where $\gamma = 1/(2\sigma^2)$ is a hyperparameter. This is one of the most popular kernels. It corresponds to an *infinite-dimensional* feature space. Intuitively, expanding the exponential behind the Gaussian kernel produces features involving powers of the input of every order: unlike a degree-$d$ polynomial kernel, the expansion does not stop at any finite degree. The feature map therefore needs infinitely many coordinates. The kernel still evaluates their inner product directly, without constructing those coordinates. It measures similarity based on distance; points close together in the input space have a kernel value close to 1, while points far apart have a value close to 0.

## 7. Positive-semidefinite Gram matrices: what makes a valid kernel?

Not every symmetric similarity function can be used as a kernel. A valid positive-semidefinite (PSD) kernel has the property that **for every finite collection of data points**, the corresponding Gram matrix is symmetric and PSD. This is the key condition behind the kernel methods in this course.

**Gram matrix.** Given points $\mathbf{x}_1,\ldots,\mathbf{x}_n$, the Gram matrix is

$$
K_{ij}=K(\mathbf{x}_i,\mathbf{x}_j).
$$

If $K$ is represented by a feature map, then

$$
K_{ij}=\langle\phi(\mathbf{x}_i),\phi(\mathbf{x}_j)\rangle.
$$

**Positive semidefiniteness.** A symmetric matrix $\mathbf K$ is PSD when

$$
\mathbf c^T\mathbf K\mathbf c\geq 0
\qquad\text{for every }\mathbf c\in\mathbb R^n.
$$

A PSD matrix may be singular: its eigenvalues are nonnegative, but some may be zero. Positive semidefinite is therefore weaker than positive definite.

### Why is a Gram matrix PSD?

For any coefficient vector $\mathbf c$,

$$
\begin{aligned}
\mathbf c^T\mathbf K\mathbf c
&=\sum_{i=1}^n\sum_{j=1}^n
  c_i c_j\langle\phi(\mathbf x_i),\phi(\mathbf x_j)\rangle\\
&=\left\|\sum_{i=1}^n c_i\phi(\mathbf x_i)\right\|^2\\
&\geq 0.
\end{aligned}
$$

The quadratic form is simply the squared norm of a linear combination of feature vectors, so it cannot be negative. Thus every Gram matrix generated by a feature map is PSD.

Conversely, a symmetric function whose Gram matrix is PSD for every finite set of points admits a feature-space representation. This is the standard positive-definite-kernel characterization (often associated with the Moore–Aronszajn theorem). Mercer's theorem is closely related, but in its classical form it gives a spectral expansion under additional assumptions on the domain and kernel.

**Practical implications:**

- A kernel must generate a symmetric PSD Gram matrix for every finite sample set, not just for one dataset.
- All eigenvalues of such a Gram matrix are nonnegative, up to numerical round-off.
- Sums and nonnegative scalar multiples of valid kernels are valid kernels; products of valid kernels are valid as well.
- Linear, polynomial (with appropriate parameters), and Gaussian/RBF kernels are standard examples.

## 8. Further Interpretations and Operations in Feature Space (via Kernels)

The kernel trick not only allows us to run algorithms implicitly in the feature space $\mathcal{F}$ but also enables us to understand and compute certain properties related to the data within that space, all without needing the explicit coordinates $\phi(\mathbf{x})$.

**Kernel Value as Similarity:**

As mentioned earlier, the kernel function $K(\mathbf{x}, \mathbf{z}) = \phi(\mathbf{x})^T \phi(\mathbf{z})$ represents the dot product between the feature vectors $\phi(\mathbf{x})$ and $\phi(\mathbf{z})$. In Euclidean space (and Hilbert spaces), the dot product is closely related to the angle between vectors. A larger, positive dot product implies the vectors point in similar directions, indicating higher similarity. Therefore, **the kernel value $K(\mathbf{x}, \mathbf{z})$ can be interpreted as a measure of similarity between the original points $\mathbf{x}$ and $\mathbf{z}$ after they have been mapped into the feature space $\mathcal{F}$**. This interpretation is fundamental to why kernels work well in algorithms like SVM (finding points similar to support vectors) or clustering (grouping similar points). Different kernels capture different notions of similarity.

**Norm of a Point in Feature Space:**

The squared Euclidean norm (or squared length) of a mapped point $\phi(\mathbf{x})$ in the feature space can be computed using the kernel function. Recall that the squared norm of a vector is its dot product with itself:

$$ \|\phi(\mathbf{x})\|^2 = \phi(\mathbf{x})^T \phi(\mathbf{x}) $$

Using the definition of the kernel, this is simply:

$$ \|\phi(\mathbf{x})\|^2 = K(\mathbf{x}, \mathbf{x}) $$

So, the diagonal elements of the Gram matrix $\mathbf{K}$ give the squared norms of the data points in the feature space. This is useful, for instance, if we need to normalize points in $\mathcal{F}$.

**Distance between Points:**

The distance between $\phi(\textbf{x}_i)$ and $\phi(\textbf{x}_{j})$ is

$$
  \|\phi(\textbf{x}_i) -\phi(\textbf{x}_{j})\|^2 = \|\phi(\textbf{x}_i)\|^2 +
  \|\phi(\textbf{x}_{j})\|^2 - 2
  \phi(\textbf{x}_i)^T\phi(\textbf{x}_{j})\\
     = K(\textbf{x}_i,\textbf{x}_i) + K (\textbf{x}_{j}, \textbf{x}_{j}) - 2 K(\textbf{x}_i,\textbf{x}_{j})
$$

which implies that

$$
  \|\phi(\textbf{x}_i) -\phi(\textbf{x}_{j})\| =
  \sqrt{K(\textbf{x}_i,\textbf{x}_i) + K (\textbf{x}_{j}, \textbf{x}_{j}) - 2 K(\textbf{x}_i,\textbf{x}_{j})}
$$

## 9. Advantages and Disadvantages of the Kernel Trick

**Advantages:**

1.  **Ability to Model Non-linearity:** Kernels allow linear algorithms to model complex, non-linear relationships and decision boundaries without changing the core algorithm itself.
2.  **Computational Efficiency:** Avoids explicit computation of potentially very high-dimensional or infinite-dimensional feature vectors $\phi(\mathbf{x})$. Calculations remain in the original input space dimension, depending only on the number of data points when computing the Gram matrix.
3.  **Modularity:** We can easily switch between different types of non-linearities by simply changing the kernel function (e.g., from polynomial to RBF).
4.  **Works with Non-vectorial Data:** Kernels can be defined for data types that are not naturally represented as fixed-size vectors, such as strings, graphs, or images, as long as a meaningful similarity function (satisfying Mercer's condition) can be defined.

**Disadvantages:**

1.  **Computational Cost with Large Datasets:** Computing and storing the Gram matrix $\mathbf{K}$ takes $O(n^2 d)$ or $O(n^2)$ time (depending on kernel complexity) and $O(n^2)$ space, where $n$ is the number of samples and $d$ is the original dimension. This becomes prohibitive for very large $n$. Algorithms using the kernel typically have a complexity related to $n^2$ or $n^3$.
2.  **Choice of Kernel and Hyperparameters:** The performance is highly sensitive to the choice of the kernel function (e.g., Linear, RBF, Polynomial) and its hyperparameters (e.g., $\gamma$ for RBF, $d$ and $c$ for Polynomial). This often requires careful tuning using techniques like cross-validation.
3.  **Interpretability:** While the decision boundary in the feature space is linear, the corresponding boundary in the original input space can be very complex and hard to interpret directly. It's less straightforward than interpreting the coefficients of a simple linear model.

## Summary

The Kernel Trick is a powerful mathematical technique that allows linear algorithms (specifically, those relying only on dot products) to operate implicitly in a high-dimensional feature space $\mathcal{F}$. By defining a kernel function $K(\mathbf{x}, \mathbf{z}) = \phi(\mathbf{x})^T \phi(\mathbf{z})$, we replace dot products in the original algorithm with kernel evaluations. This avoids the potentially expensive computation of the feature map $\phi$ while achieving the effect of mapping data to a space where it might be linearly separable or where linear patterns might emerge. Key aspects include:

*   **Feature Mapping:** Transforming data $\mathbf{x} \in \mathcal{X}$ to $\phi(\mathbf{x}) \in \mathcal{F}$.
*   **Kernel Function:** $K(\mathbf{x}, \mathbf{z})$ computes the dot product in $\mathcal{F}$ directly.
*   **Common Kernels:** Linear, Polynomial, RBF (Gaussian).
*   **PSD kernel condition:** Characterizes valid kernels through positive-semidefinite Gram matrices.
*   **Applications:** Kernel K-means, Kernel Ridge Regression, Kernel PCA, and Kernel LDA. The shared sample-based formulation is discussed in [Dual Representation and the Representer Theorem](Dual-Representation-and-Representer-Theorem.md).
*   **Trade-offs:** Enables non-linearity but can be computationally expensive for large datasets and requires careful kernel selection/tuning.

## 10. Kernel K-means Clustering

### Review: Standard K-means Algorithm

K-means is a widely used clustering algorithm that partitions a dataset into $k$ clusters by minimizing the sum of squared distances between each point and its assigned cluster centroid.

**Algorithm Steps:**
1. **Initialization:** Randomly select $k$ initial centroids $\boldsymbol{\mu}_1, \ldots, \boldsymbol{\mu}_k$.
2. **Assignment Step:** Assign each data point $\mathbf{x}_j$ to the nearest centroid:
   $  i^* = \arg\min_{i} \left\{ \|\mathbf{x}_j - \boldsymbol{\mu}_i\|^2 \right\}   $
3. **Update Step:** Recompute each centroid as the mean of the points assigned to it:
   $
   \boldsymbol{\mu}_i = \frac{1}{|C_i|} \sum_{\mathbf{x}_j \in C_i} \mathbf{x}_j
   $
4. **Repeat** steps 2 and 3 until convergence (i.e., assignments no longer change or centroids stabilize).

**Objective Function:**

$$
SSE(\mathcal{C}) = \sum_{i=1}^{k} \sum_{\mathbf{x}_j \in C_i} \|\mathbf{x}_j - \boldsymbol{\mu}_i\|^2
$$

**Limitation:**  
K-means can only find clusters separated by linear boundaries. It fails when clusters have nonlinear structure.

---

### Kernel K-means: Motivation

To overcome the linearity limitation, Kernel K-means uses the **kernel trick** to implicitly map data into a higher-dimensional feature space where clusters may become linearly separable.

- Let $\phi(\mathbf{x})$ be a mapping from the input space to a (possibly infinite-dimensional) feature space.
- Instead of computing $\phi(\mathbf{x})$ explicitly, we use a kernel function $K(\mathbf{x}, \mathbf{z}) = \langle \phi(\mathbf{x}), \phi(\mathbf{z}) \rangle$.

---

### Kernel K-means Algorithm

**Definitions:**
- Let $\mathbf{K}$ be the $n \times n$ kernel matrix with $K_{ij} = K(\mathbf{x}_i, \mathbf{x}_j)$.
- The centroid of cluster $C_i$ in feature space is:
- 
  $$
  \boldsymbol{\mu}_i^\phi = \frac{1}{n_i} \sum_{\mathbf{x}_j \in C_i} \phi(\mathbf{x}_j)
  $$

**Distance in Feature Space:**
The squared distance between a point and a cluster centroid in feature space can be computed using only kernel values:

$$
\|\phi(\mathbf{x}_j) - \boldsymbol{\mu}_i^\phi\|^2 = K(\mathbf{x}_j, \mathbf{x}_j) - \frac{2}{n_i} \sum_{\mathbf{x}_a \in C_i} K(\mathbf{x}_a, \mathbf{x}_j) + \frac{1}{n_i^2} \sum_{\mathbf{x}_a, \mathbf{x}_b \in C_i} K(\mathbf{x}_a, \mathbf{x}_b)
$$

**Algorithm Steps:**
1. **Initialization:** Randomly assign points to $k$ clusters.
2. **For each cluster $C_i$ and each point $\mathbf{x}_j$:**
   - Compute:
     - $\text{sqnorm}_i = \frac{1}{n_i^2} \sum_{\mathbf{x}_a, \mathbf{x}_b \in C_i} K(\mathbf{x}_a, \mathbf{x}_b)$
     - $\text{avg}_{ji} = \frac{1}{n_i} \sum_{\mathbf{x}_a \in C_i} K(\mathbf{x}_a, \mathbf{x}_j)$
   - Compute the distance:
     $d(\mathbf{x}_j, C_i) = \text{sqnorm}_i - 2 \cdot \text{avg}_{ji}$

     The term $K(\mathbf{x}_j,\mathbf{x}_j)$ from the full squared-distance formula is omitted here because it does not depend on the candidate cluster $C_i$ and therefore cannot change the assignment. Add it when reporting the actual squared distance; for the RBF kernel it is equal to 1.
3. **Assignment Step:** Assign each point to the cluster with the minimum $d(\mathbf{x}_j, C_i)$.
4. **Repeat** steps 2 and 3 until convergence.

**Objective Function in Kernel Space:**

$$
\min_{\mathcal{C}} \; SSE(\mathcal{C}) =
\sum_{i=1}^k \sum_{\mathbf{x}_j \in C_i}
\|\phi(\mathbf{x}_j) - \boldsymbol{\mu}_i^\phi\|^2
$$

---

### Notes

- If the kernel is linear ($K(\mathbf{x}, \mathbf{z}) = \mathbf{x}^T \mathbf{z}$), Kernel K-means reduces to standard K-means.
- Using nonlinear kernels (e.g., Gaussian/RBF), Kernel K-means can find clusters with nonlinear boundaries.
- All computations are performed using kernel values; the explicit mapping $\phi(\mathbf{x})$ is never needed.

---

### Example: Gaussian Kernel

With the Gaussian (RBF) kernel:
$$
K(\mathbf{x}_i, \mathbf{x}_j) = \exp\left(-\frac{\|\mathbf{x}_i - \mathbf{x}_j\|^2}{2\sigma^2}\right)
$$
Kernel K-means can separate concentric or otherwise nonlinearly separable clusters.

---

### Example: clustering concentric circles

We compare ordinary K-means with RBF Kernel K-means on the same two-dimensional dataset. The two groups form concentric circles, so they cannot be separated by a single linear boundary in the input space.

The implementation below uses the kernel-distance formula derived above. It constructs the Gram matrix once and performs every assignment step using kernel values; no explicit feature map or feature-space centroid is computed. Multiple random initializations are used because, like ordinary K-means, Kernel K-means can converge to different local minima.

The true labels are **not** supplied to either clustering algorithm. They are used only afterward to calculate the Adjusted Rand Index (ARI), an external measure of agreement between the discovered partition and the known groups.

```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.datasets import make_circles
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler


# Generate two concentric circles.
X, y = make_circles(
    n_samples=600,
    factor=0.35,
    noise=0.06,
    random_state=7,
)
X = StandardScaler().fit_transform(X)

# Ordinary K-means in the original input space.
kmeans = KMeans(n_clusters=2, n_init=20, random_state=7)
labels_kmeans = kmeans.fit_predict(X)


def kernel_kmeans(K, n_clusters=2, n_init=10, max_iter=100, random_state=7):
    """Kernel K-means using only the Gram matrix K."""
    rng = np.random.default_rng(random_state)
    n_samples = K.shape[0]
    diagonal = np.diag(K)
    best_labels = None
    best_objective = np.inf

    for _ in range(n_init):
        # Start from a random, balanced partition.
        labels = np.arange(n_samples) % n_clusters
        rng.shuffle(labels)
        valid = True

        for _ in range(max_iter):
            distances = np.full((n_samples, n_clusters), np.inf)

            for cluster in range(n_clusters):
                members = np.flatnonzero(labels == cluster)
                if members.size == 0:
                    valid = False
                    break

                K_cluster = K[np.ix_(members, members)]
                distances[:, cluster] = (
                    diagonal
                    - 2 * K[:, members].mean(axis=1)
                    + K_cluster.mean()
                )

            if not valid:
                break

            new_labels = distances.argmin(axis=1)

            if np.array_equal(new_labels, labels):
                break

            # Restart if an update produces an empty cluster.
            if np.unique(new_labels).size < n_clusters:
                valid = False
                break

            labels = new_labels

        if not valid or np.unique(labels).size != n_clusters:
            continue

        # The sum of squared feature-space distances for this partition.
        objective = 0.0
        for cluster in range(n_clusters):
            members = np.flatnonzero(labels == cluster)
            K_cluster = K[np.ix_(members, members)]
            objective += (
                diagonal[members].sum()
                - K_cluster.sum() / members.size
            )

        if objective < best_objective:
            best_objective = objective
            best_labels = labels.copy()

    if best_labels is None:
        raise RuntimeError("Kernel K-means failed to find a valid partition.")

    return best_labels, best_objective


# Build the RBF Gram matrix and run Kernel K-means.
gamma = 1.0
K = rbf_kernel(X, gamma=gamma)
labels_kernel, kernel_objective = kernel_kmeans(K)

# The true labels are used only to evaluate the unsupervised results.
print(f"Ordinary K-means ARI: {adjusted_rand_score(y, labels_kmeans):.3f}")
print(f"Kernel K-means ARI:  {adjusted_rand_score(y, labels_kernel):.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=12)
axes[0].set_title("Original data (true groups)")

axes[1].scatter(X[:, 0], X[:, 1], c=labels_kmeans, cmap="coolwarm", s=12)
axes[1].set_title("Ordinary K-means")

axes[2].scatter(X[:, 0], X[:, 1], c=labels_kernel, cmap="coolwarm", s=12)
axes[2].set_title("RBF Kernel K-means")

for ax in axes:
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()
```

### Interpreting the result

For this dataset and these fixed parameters, ordinary K-means has an ARI close to zero: its linear Voronoi partition cuts the circular structure into angular regions rather than recovering the inner and outer rings. RBF Kernel K-means recovers the two rings (ARI = 1.0 in this run).

This is an illustrative example, not a guarantee that Kernel K-means always outperforms K-means. Its result depends on the kernel, its parameters (here, $\\gamma=1$), and initialization. The code uses several restarts and retains the partition with the smallest feature-space within-cluster sum of squares.

## Exercises

1. Take $\mathbf{x} = (x_1, x_2) \in \mathbb{R}^2$ and $K(\mathbf{x}, \mathbf{z}) = (1 + \mathbf{x}^\top \mathbf{z})^2$. Find an explicit feature map $\phi$ with $K(\mathbf{x}, \mathbf{z}) = \phi(\mathbf{x})^\top \phi(\mathbf{z})$, and count the dimension of the feature space.
2. Use the PSD kernel condition to decide which of $K(\mathbf{x},\mathbf{z}) = \|\mathbf{x}-\mathbf{z}\|$, $K(\mathbf{x},\mathbf{z}) = (\mathbf{x}^\top\mathbf{z})^3$ and $K(\mathbf{x},\mathbf{z}) = \mathbf{x}^\top \mathbf{z} - 1$ are valid kernels. For the invalid ones, exhibit a finite set of points whose Gram matrix has a negative eigenvalue.
3. Kernel ridge regression solves $(K + \lambda I)\alpha = y$. Show that when $\lambda \to 0$ and $K$ is invertible this interpolates the data, and explain why a large $\sigma$ in the RBF kernel makes the solution smoother (hint: look at the Gram matrix).
4. Derive kernel k-means from the SSE identity of the standard algorithm, and check that with the linear kernel every formula reduces to the usual k-means update.
5. The cost of the kernel trick is the $n \times n$ Gram matrix. Estimate the memory for $n = 10^5$ stored in float64, and explain which part of the algorithm (computation, storage, or both) the kernel trick actually saves.

---

## Sources

- Schölkopf, B. and Smola, A., *Learning with Kernels*, MIT Press, 2002 (Ch. 1–2).
- Hofmann, T., Schölkopf, B. and Smola, A., "Kernel Methods in Machine Learning", *Annals of Statistics* 36(3), 2008.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., §12.3.
- Burges, C., "A Tutorial on Support Vector Machines for Pattern Recognition", *Data Mining and Knowledge Discovery* 2, 1998 (the kernel part only; the SVM part is a topic of another course).
