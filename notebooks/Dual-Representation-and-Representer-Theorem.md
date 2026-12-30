# Dual Representation and the Representer Theorem

<div class="langswitch langswitch-ltr">
  <strong>English</strong> · <a href="../fa/Dual-Representation-and-Representer-Theorem.md">فارسی</a>
</div>

## 1. From feature vectors to training-sample coefficients

Let $\{(\mathbf{x}_i,y_i)\}_{i=1}^n$ be the training set and $\phi:\mathcal X\to\mathcal F$ a feature map. Put the mapped observations in the columns of

$$
\mathbf{\Phi}=
\begin{bmatrix}\phi(\mathbf{x}_1)&\cdots&\phi(\mathbf{x}_n)\end{bmatrix}.
$$

A linear predictor in feature space is $f(\mathbf{x})=\mathbf{w}^T\phi(\mathbf{x})$. If its weight vector belongs to the span of the mapped training observations, then

$$
\mathbf{w}=\mathbf{\Phi}\boldsymbol{\alpha}
=\sum_{i=1}^n\alpha_i\phi(\mathbf{x}_i).
$$

Using $K(\mathbf{x},\mathbf{z})=\langle\phi(\mathbf{x}),\phi(\mathbf{z})\rangle$,

$$
f(\mathbf{x})
=\sum_{i=1}^n\alpha_iK(\mathbf{x}_i,\mathbf{x})
=\boldsymbol{\alpha}^T\mathbf{k}(\mathbf{x}),
$$

where $\mathbf{k}(\mathbf{x})=[K(\mathbf{x}_1,\mathbf{x}),\ldots,K(\mathbf{x}_n,\mathbf{x})]^T$. For the training set, the Gram matrix is $\mathbf K=\mathbf{\Phi}^T\mathbf{\Phi}$ and fitted values are $\mathbf K\boldsymbol{\alpha}$.

This is a **dual representation**: the model is described by coefficients associated with training observations, rather than explicit coordinates in the possibly high-dimensional feature space.

## 2. Four related but distinct ideas

- **Feature mapping** specifies $\phi(\mathbf{x})$, the representation in which a linear method is applied.
- **Kernel trick** replaces feature-space inner products with evaluations of $K(\mathbf{x},\mathbf{z})$.
- **Dual representation** expresses a solution or predictor as a combination of mapped training observations, hence as a kernel expansion.
- **Dual optimization problem** usually means an optimization problem derived from a primal problem, often using Lagrange multipliers.

These terms should not be used interchangeably. A method can have a dual representation without its derivation being a Lagrangian dual optimization problem.

## 3. The Representer Theorem

The Representer Theorem explains why a broad class of regularized learning problems in a reproducing kernel Hilbert space (RKHS) has a solution that is a finite expansion over the training observations. Consider

$$
\min_{f\in\mathcal H}
\left[
\sum_{i=1}^n L(y_i,f(\mathbf{x}_i))
+\lambda\,\Omega(\|f\|_{\mathcal H})
\right],
$$

where the loss depends on the values of $f$ at the training points and the regularizer is a nondecreasing function of the RKHS norm. Under the theorem's standard conditions, a minimizer can be written as

$$
f^*(\mathbf{x})=\sum_{i=1}^n\alpha_iK(\mathbf{x}_i,\mathbf{x}).
$$

### Geometric intuition

Decompose a candidate function into orthogonal components $f=f_{\parallel}+f_{\perp}$, where $f_{\parallel}$ lies in the span of $K(\mathbf{x}_i,\cdot)$ and $f_{\perp}$ is orthogonal to that span in the RKHS. By the reproducing property,

$$
f_{\perp}(\mathbf{x}_i)
=\langle f_{\perp},K(\mathbf{x}_i,\cdot)\rangle_{\mathcal H}=0.
$$

Thus, $f_{\perp}$ changes none of the training predictions and does not change the empirical loss. But

$$
\|f\|_{\mathcal H}^2
=\|f_{\parallel}\|_{\mathcal H}^2+\|f_{\perp}\|_{\mathcal H}^2.
$$

A norm-based regularizer cannot benefit from a nonzero $f_{\perp}$. A minimizer can therefore be chosen with $f_{\perp}=0$, yielding the finite kernel expansion. This theorem applies to a specified class of regularized empirical-risk problems; it is not a blanket explanation for every kernel algorithm.

## 4. Kernel Ridge Regression: the direct application

Kernel Ridge Regression (KRR) minimizes squared error with an RKHS norm penalty:

$$
\min_{f\in\mathcal H}
\left[
\frac12\sum_{i=1}^n(y_i-f(\mathbf{x}_i))^2
+\frac{\lambda}{2}\|f\|_{\mathcal H}^2
\right].
$$

By the theorem, write $f(\mathbf{x})=\sum_j\alpha_jK(\mathbf{x}_j,\mathbf{x})$. The training predictions are $\mathbf K\boldsymbol{\alpha}$ and

$$
\|f\|_{\mathcal H}^2
=\boldsymbol{\alpha}^T\mathbf K\boldsymbol{\alpha}.
$$

The problem becomes

$$
\min_{\boldsymbol{\alpha}}
\left[
\frac12\|\mathbf y-\mathbf K\boldsymbol{\alpha}\|^2
+\frac{\lambda}{2}\boldsymbol{\alpha}^T\mathbf K\boldsymbol{\alpha}
\right].
$$

Differentiating and setting the gradient to zero gives

$$
\mathbf K(\mathbf K\boldsymbol{\alpha}-\mathbf y)
+\lambda\mathbf K\boldsymbol{\alpha}=0.
$$

A standard solution is

$$
(\mathbf K+\lambda\mathbf I)\boldsymbol{\alpha}=\mathbf y,
\qquad
\hat y(\mathbf{x})=\boldsymbol{\alpha}^T\mathbf{k}(\mathbf{x}).
$$

Factors of $n$ in $\lambda$ depend on whether the empirical loss is written as a sum or an average. An unpenalized intercept also needs separate handling, commonly by centering. See [Kernel Regression](Kernel-Regression.ipynb).

## 5. Kernel PCA: a related span argument, not the same theorem

Let $\mathbf{\Phi}_c$ contain centered feature vectors. The feature-space covariance operator is

$$
\mathbf C=\frac1n\mathbf{\Phi}_c\mathbf{\Phi}_c^T.
$$

Every eigenvector $\mathbf v$ associated with a nonzero eigenvalue lies in the range of $\mathbf{\Phi}_c$, so write $\mathbf v=\mathbf{\Phi}_c\boldsymbol{\alpha}$. Substituting into $\mathbf C\mathbf v=\lambda\mathbf v$ and multiplying by $\mathbf{\Phi}_c^T$ gives

$$
\mathbf K_c\boldsymbol{\alpha}
=n\lambda\boldsymbol{\alpha},
\qquad
\mathbf K_c=\mathbf{\Phi}_c^T\mathbf{\Phi}_c.
$$

Kernel PCA therefore uses the same sample-based coefficient representation. Its finite-dimensional reduction follows from the range of the covariance operator and its eigenproblem, not directly from the regularized-risk Representer Theorem. See [Kernel PCA](Kernel-PCA.ipynb) for centering, normalization, and out-of-sample projections.

## 6. Kernel LDA: the discriminant direction lies in the sample span

Kernel LDA seeks discriminant directions in feature space. Let $\mathbf{\Phi}$ contain mapped training observations. Relevant directions can be sought in their span:

$$
\mathbf w=\mathbf{\Phi}\boldsymbol{\alpha}.
$$

For the two-class formulation in the Kernel LDA notebook, $\mathbf q$ encodes the difference of class means and $\mathbf H_W$ encodes within-class centering:

$$
\boldsymbol{\Delta}_{\phi}=\mathbf{\Phi}\mathbf q,
\qquad
\mathbf S_W^\phi=\mathbf{\Phi}\mathbf H_W\mathbf{\Phi}^T.
$$

With $\mathbf K=\mathbf{\Phi}^T\mathbf{\Phi}$, Fisher's criterion becomes

$$
J(\boldsymbol{\alpha})=
\frac{(\boldsymbol{\alpha}^T\mathbf K\mathbf q)^2}
{\boldsymbol{\alpha}^T\mathbf K\mathbf H_W\mathbf K\boldsymbol{\alpha}}.
$$

The score for a new point is again a kernel expansion:

$$
g(\mathbf{x})=\boldsymbol{\alpha}^T\mathbf{k}(\mathbf{x}).
$$

The notebook uses a particular ridge-stabilized linear system to obtain coefficients. This is a specific numerical formulation, not a universal closed-form solution for every Kernel Fisher Discriminant Analysis method. The span argument is also not the same theorem as the RKHS Representer Theorem used for KRR. See [Kernel LDA](Kernel-LDA.ipynb).

## 7. Comparison and recommended learning order

| Method | Main problem | Justification for sample-based representation |
|---|---|---|
| Kernel Regression | Regularized prediction | Direct application of the Representer Theorem |
| Kernel PCA | Feature-space covariance eigenproblem | Nonzero eigenvectors lie in the range of the mapped samples |
| Kernel LDA | Fisher discrimination | Relevant directions can be sought in the span of mapped samples |

The recommended sequence is **Kernel Regression → Kernel PCA → Kernel LDA**. Regression is the clearest entry point because the Representer Theorem applies directly and leads to a familiar linear system. PCA then reuses the coefficient representation in an unsupervised eigenproblem. LDA comes last because it additionally requires class means, within-class scatter, and Fisher's criterion.

The common computational pattern is the Gram matrix and coefficients indexed by training samples. The mathematical justification is method-dependent.

## Further reading

- [The Kernel Method (Kernel Trick)](Kernel-Trick.md)
- [Kernel Regression](Kernel-Regression.ipynb)
- [Kernel PCA](Kernel-PCA.ipynb)
- [Kernel LDA](Kernel-LDA.ipynb)
- Schölkopf, B., Herbrich, R., and Smola, A. J. (2001). *A Generalized Representer Theorem*. COLT.
- Schölkopf, B. and Smola, A. J. (2002). *Learning with Kernels*. MIT Press.
