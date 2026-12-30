# Appendix: Hilbert Spaces and Reproducing Kernel Hilbert Spaces

<div class="langswitch langswitch-ltr">
  <strong>English</strong> · <a href="#lang-fa">فارسی</a>
</div>

This appendix introduces only the functional-analysis ideas needed to understand kernel methods in this course. It is not a full course in functional analysis. The main goal is to explain what a Hilbert space is, why kernels are connected to spaces of functions, and how this connection supports kernel algorithms and the Representer Theorem.

## 1. From a normed space to an inner-product space

A **vector space** is a collection of objects that can be added and multiplied by scalars. The objects need not be ordinary finite-dimensional coordinate vectors; they may also be functions.

A **norm** assigns a nonnegative length to each vector. For a real vector space $V$, a norm is a function $\|\cdot\|:V\to\mathbb{R}$ satisfying:

1. $\|v\|\geq 0$, and $\|v\|=0$ exactly when $v=0$;
2. $\|av\|=|a|\,\|v\|$ for every scalar $a$;
3. $\|u+v\|\leq\|u\|+\|v\|$ (the triangle inequality).

For example, in $\mathbb{R}^p$, the Euclidean norm is $\|x\|_2=\sqrt{x^Tx}$. A norm allows us to discuss lengths and convergence, but by itself it does not necessarily define angles.

An **inner product** is a stronger structure. In a real vector space, it assigns a scalar $\langle u,v\rangle$ to each pair of vectors and satisfies bilinearity, symmetry, and positive definiteness. It induces a norm:

$$
\|v\|=\sqrt{\langle v,v\rangle}.
$$

In ordinary Euclidean space, the inner product is the familiar dot product. In a function space, an inner product may instead be defined through an integral or by another rule. The important point is that it gives us a consistent way to discuss lengths, angles, and orthogonality.

## 2. What makes an inner-product space a Hilbert space?

An inner-product space is a **Hilbert space** if it is also **complete** with respect to the norm induced by its inner product.

Completeness concerns Cauchy sequences. A sequence $(v_n)$ is Cauchy if its elements eventually become arbitrarily close to one another:

$$
\forall\epsilon>0,\ \exists N:\quad
m,n\geq N\Rightarrow\|v_m-v_n\|<\epsilon.
$$

The space is complete if every Cauchy sequence converges to a limit that belongs to the same space. Informally, the space does not omit limits that should be present.

Finite-dimensional Euclidean spaces with their usual inner product are Hilbert spaces. Hilbert spaces can also be infinite-dimensional. This is important for kernel methods: the feature space associated with a kernel need not have a finite number of coordinates.

## 3. Why are functions involved?

In kernel methods, we often map an input $x$ to a feature representation $\phi(x)$. It is useful to interpret the feature space as a space of functions rather than as a list of explicit coordinates.

Let $\mathcal{X}$ be the input domain. A function space $\mathcal{H}$ consists of functions such as

$$
f:\mathcal{X}\to\mathbb{R}.
$$

If $\mathcal{H}$ is equipped with an inner product, then we can measure the length of a function using

$$
\|f\|_{\mathcal{H}}
=\sqrt{\langle f,f\rangle_{\mathcal{H}}}.
$$

This norm measures the size of a function according to the geometry chosen for the function space. It is not generally the same as the Euclidean norm of the function's values on a particular finite dataset.

## 4. The reproducing property

A **Reproducing Kernel Hilbert Space (RKHS)** is a Hilbert space of functions in which evaluating a function at any fixed input is a continuous linear operation.

For every $x\in\mathcal{X}$, there is a function $k(\cdot,x)\in\mathcal{H}$ such that, for every $f\in\mathcal{H}$,

$$
f(x)=\langle f,k(\cdot,x)\rangle_{\mathcal{H}}.
$$

This is the **reproducing property**. The notation $k(\cdot,x)$ means that the second argument is fixed at $x$, while the first argument remains the variable of the function.

The central idea is simple: evaluating $f$ at $x$ is equivalent to taking an inner product with a particular function associated with $x$. In particular, setting $f=k(\cdot,z)$ gives

$$
\langle k(\cdot,z),k(\cdot,x)\rangle_{\mathcal{H}}
=k(x,z).
$$

Thus, the kernel value is the inner product between two kernel sections. This identity explains why the same function $k$ both evaluates functions and describes inner products in the RKHS.

## 5. Positive-definite kernels and the Moore–Aronszajn theorem

A real-valued symmetric function $k:\mathcal{X}\times\mathcal{X}\to\mathbb{R}$ is positive definite if, for every finite set $x_1,\ldots,x_n$ and every $c\in\mathbb{R}^n$,

$$
\sum_{i=1}^{n}\sum_{j=1}^{n}
c_ic_j k(x_i,x_j)\geq 0.
$$

Equivalently, every finite Gram matrix $K_{ij}=k(x_i,x_j)$ is positive semidefinite.

The **Moore–Aronszajn theorem** establishes the fundamental connection:

- Every RKHS has a unique reproducing kernel, and that kernel is positive definite.
- Every positive-definite kernel defines a unique RKHS in which it is the reproducing kernel.

This is why checking positive semidefiniteness of Gram matrices is central to kernel methods: it guarantees that the kernel corresponds to a legitimate inner-product geometry.

One way to understand the construction is to start with finite linear combinations of kernel sections:

$$
f(\cdot)=\sum_{i=1}^{m}\alpha_i k(\cdot,x_i).
$$

Their inner product is defined consistently by the kernel values:

$$
\left\langle
\sum_i\alpha_i k(\cdot,x_i),
\sum_j\beta_j k(\cdot,z_j)
\right\rangle_{\mathcal{H}}
=
\sum_{i,j}\alpha_i\beta_j k(x_i,z_j).
$$

After identifying zero-norm functions and completing this inner-product space, we obtain the RKHS. The finite span of kernel sections is therefore dense in the RKHS. This does **not** mean that every element must be a finite linear combination; rather, every element can be approximated in the RKHS norm by such combinations.

## 6. The canonical feature map and the kernel trick

For a positive-definite kernel, a natural feature map into its RKHS is

$$
\phi(x)=k(\cdot,x).
$$

The reproducing property gives

$$
\langle\phi(x),\phi(z)\rangle_{\mathcal{H}}
=
\langle k(\cdot,x),k(\cdot,z)\rangle_{\mathcal{H}}
=k(x,z).
$$

This is exactly the kernel identity used throughout the course. We can reason about feature-space inner products without explicitly constructing the function-valued feature vectors.

The canonical RKHS feature map is one valid feature representation. Other feature maps may represent the same kernel, possibly in a different Hilbert space. The geometry relevant to kernel algorithms is determined by the inner products, not by a particular choice of coordinates.

## 7. Connection to the Representer Theorem and kernel regression

Consider a function represented by a finite expansion over the training inputs:

$$
f(\cdot)=\sum_{i=1}^{n}\alpha_i k(\cdot,x_i).
$$

Its RKHS norm is

$$
\begin{aligned}
\|f\|_{\mathcal{H}}^2
&=\left\langle
\sum_i\alpha_i k(\cdot,x_i),
\sum_j\alpha_j k(\cdot,x_j)
\right\rangle_{\mathcal{H}}\\
&=\sum_{i,j}\alpha_i\alpha_j k(x_i,x_j)
=\boldsymbol{\alpha}^T K\boldsymbol{\alpha}.
\end{aligned}
$$

Its values on the training inputs are

$$
\mathbf{f}=K\boldsymbol{\alpha},
$$

and its value at a new input $x$ is

$$
f(x)=\sum_{i=1}^{n}\alpha_i k(x_i,x).
$$

These formulas explain why kernel ridge regression can be computed using a Gram matrix and a finite coefficient vector rather than explicit feature coordinates.

The **Representer Theorem** gives a stronger optimization statement. Under its standard conditions, for an objective that depends on a function through its values on the training data and includes a nondecreasing regularization term in the RKHS norm, at least one minimizer lies in the finite span of the kernel sections at the training inputs. This justifies searching for a solution of the form above.

Do not confuse this theorem with every use of sample-based coefficients in kernel methods. Kernel PCA and Kernel LDA also admit sample-based formulations, but their mathematical justifications are not simply the standard Representer Theorem for regularized empirical risk minimization. The course discusses these distinctions in [Dual Representation and the Representer Theorem](Dual-Representation-and-Representer-Theorem.md).

## 8. What to remember

| Concept | Meaning in this course |
|---|---|
| Normed space | A vector space with a rule for measuring vector lengths. |
| Inner-product space | A vector space with a product that defines lengths, angles, and orthogonality. |
| Hilbert space | A complete inner-product space; it may be infinite-dimensional. |
| RKHS | A Hilbert space of functions where evaluation at a point is an inner product. |
| Reproducing kernel | The function $k$ satisfying $f(x)=\langle f,k(\cdot,x)\rangle_{\mathcal H}$. |
| Positive-definite kernel | A symmetric function whose every finite Gram matrix is PSD. |
| Representer Theorem | Under suitable regularized-learning conditions, an optimizer has a finite expansion over training inputs. |

The essential message is that an RKHS supplies a mathematically precise function-space geometry for kernel methods. The kernel gives us access to that geometry through inner products, while the Representer Theorem explains why many regularized learning problems can be solved using only finitely many training-sample coefficients.

## Further reading

- Aronszajn, N. (1950). “Theory of Reproducing Kernels.” *Transactions of the American Mathematical Society*, 68(3), 337–404.
- Schölkopf, B. and Smola, A. J. (2002). *Learning with Kernels*. MIT Press.
- [Kernel Trick](Kernel-Trick.md)
- [Dual Representation and the Representer Theorem](Dual-Representation-and-Representer-Theorem.md)
- [Kernel Regression](Kernel-Regression.ipynb)
