# Appendix: Maximum Likelihood Estimation (MLE)

**Mahmood Amintoosi, Fall 2026**

Computer Science Dept, Ferdowsi University of Mashhad

The definitions and figures follow chapter 3 of *Pattern Classification* by Duda, Hart, and Stork
({cite}`Duda2000`). This page follows [Naive Bayes](Naive-Bayes.ipynb): there we needed
class-conditional Gaussian densities, but their means and covariance matrices were unknown.
MLE answers the resulting question by estimating those parameters from training observations.
The estimates are then used in [Bayesian Decision Theory](Bayesian-Decision-Theory.ipynb).

**Learning objectives.** By the end you should be able to

1. write the likelihood and the log-likelihood of a Gaussian sample and say why the logarithm
   is taken;
2. derive the MLE of the mean and of the variance of a univariate Gaussian;
3. derive the MLE of the mean vector and of the covariance matrix of a multivariate Gaussian;
4. say in what sense these estimates are biased, and when a full-covariance Gaussian MLE may
   fail to exist or yield a singular covariance estimate;
5. explain how the estimates are plugged into the Bayes decision rule, and how that gives LDA
   and QDA.

<div class="langswitch langswitch-ltr">
  <strong>English</strong> · <a href="../../fa/MLE-Introduction/">فارسی</a>
</div>

## 1. Why do we need MLE?

In the [Naive Bayes](Naive-Bayes.ipynb) notebook, we classified an object using
$P(\omega_j\mid\mathbf{x})\propto p(\mathbf{x}\mid\omega_j)P(\omega_j)$. For discrete
features, conditional probabilities can be estimated by counting. For continuous features, a
common model is Gaussian, but its mean and variance (or mean vector and covariance matrix) are
unknown. We need a principled way to estimate them from the training observations. MLE chooses
parameter values that make the observed data most compatible with the assumed model.

---

## 2. Probability density and likelihood

For observed data $\mathcal D$, the likelihood is defined by

$
L(\theta\mid\mathcal D)\;:=\;p(\mathcal D\mid\theta).
$

These are **not two different quantities**. They are the same mathematical expression, written
with two notations to emphasise two viewpoints: $p(\mathcal D\mid\theta)$ is the joint
probability (or joint density for continuous data) of the observations under a fixed parameter
$\theta$; $L(\theta\mid\mathcal D)$ views that same expression as a function of $\theta$, with
the observed dataset held fixed. A likelihood is not generally a probability distribution over
parameters and need not integrate to one.

**Key Distinction:**  
It is crucial to distinguish between the **probability density function** $p(x|\theta)$ and the **likelihood function** $L(\theta|\mathcal{D})$:
1.  **$p(x|\theta)$**: Describes the distribution of the data $x$ for fixed parameters $\theta$.
2.  **$L(\theta|\mathcal{D})$**: Describes the probability of the dataset $\mathcal{D}$ for fixed observed data, viewed as a function of $\theta$.

The likelihood is a function of $\theta$, defined on the **parameter space**; the density is a
function of $x$, defined on the **feature space**. A likelihood is not generally a probability
distribution over parameters and need not integrate to one. For continuous data, $P(X=5)=0$,
even though the density at 5 may be positive. The functional form of the likelihood need not
look like the density as a function of the observation.

![](img/Duda-Figure-3.1.png)

**Figure 3.1:** The top graph shows several training points in one dimension, known or assumed to be drawn from a Gaussian of a particular variance, but unknown mean. Four of the infinite number of candidate source distributions are shown in dashed lines. The middle figure shows the likelihood $p(\mathcal{D}|\theta)$ as a function of the mean. If we had a very large number of training points, this likelihood would be very narrow. The value that maximizes the likelihood is marked $\hat{\theta}$; it also maximizes the logarithm of the likelihood — i.e., the log-likelihood $\ell(\theta)$, shown at the bottom. Note especially that the likelihood lies in a different space from $p(x|\hat{\theta})$, and the two can have different functional forms.

---

## 3. MLE for a Univariate Gaussian

We begin with the simplest case: estimating the parameters of a univariate Gaussian distribution. This serves as the foundation for understanding the multivariate case used in pattern classification.

### 3.1 Problem Definition

Let $\mathcal{D} = \{x_1, x_2, \dots, x_n\}$ be a dataset consisting of $n$ independent and identically distributed (i.i.d.) samples. We assume each sample is drawn from a univariate Gaussian distribution:

$$p(x | \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$

where:
*   $\mu$ is the mean (location parameter).
*   $\sigma^2$ is the variance (scale parameter).

### 3.2 The Likelihood Function

The likelihood function $L(\mu, \sigma^2)$ is the joint probability density of the observed data, assuming independence:

$$
\begin{aligned}
L(\mu, \sigma^2) &= p(\mathcal{D} | \mu, \sigma^2) \\
&= \prod_{k=1}^n p(x_k | \mu, \sigma^2) \\
&= \prod_{k=1}^n \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x_k - \mu)^2}{2\sigma^2}\right) \\
&= \left( \frac{1}{\sqrt{2\pi\sigma^2}} \right)^n \exp\left( -\sum_{k=1}^n \frac{(x_k - \mu)^2}{2\sigma^2} \right)
\end{aligned}
$$

### 3.3 The Log-Likelihood Function

Directly maximizing $L(\mu, \sigma^2)$ is computationally difficult due to the product of exponentials. Since the logarithm is a strictly monotonic function, maximizing the log-likelihood $\ell(\mu, \sigma^2)$ yields the same parameter estimates as maximizing the likelihood.

$$
\begin{aligned}
\ell(\mu, \sigma^2) &= \log L(\mu, \sigma^2) \\
&= \sum_{k=1}^n \log \left( \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x_k - \mu)^2}{2\sigma^2}\right) \right) \\
&= \sum_{k=1}^n \left[ -\frac{1}{2} \log(2\pi) - \frac{1}{2} \log(\sigma^2) - \frac{(x_k - \mu)^2}{2\sigma^2} \right] \\
&= -\frac{n}{2} \log(2\pi) - \frac{n}{2} \log(\sigma^2) - \frac{1}{2\sigma^2} \sum_{k=1}^n (x_k - \mu)^2
\end{aligned}
$$

### 3.4 Estimating the Mean ($\mu$)

To find the Maximum Likelihood Estimate (MLE) $\hat{\mu}$, we take the partial derivative of $\ell$ with respect to $\mu$ and set it to zero:

$$
\frac{\partial \ell}{\partial \mu} = \sum_{k=1}^n \frac{(x_k - \mu)}{\sigma^2} = \frac{1}{\sigma^2} \sum_{k=1}^n (x_k - \mu) = 0
$$

Solving for $\mu$:

$$
\sum_{k=1}^n x_k - n\hat{\mu} = 0 \implies \hat{\mu} = \frac{1}{n} \sum_{k=1}^n x_k
$$

**Result:** The MLE for the mean is the **sample mean**.

### 3.5 Estimating the Variance ($\sigma^2$)

To find the MLE $\hat{\sigma}^2$, we take the partial derivative of $\ell$ with respect to $\sigma^2$. Let $\tau = \sigma^2$ for simpler differentiation:

$$
\frac{\partial \ell}{\partial \tau} = -\frac{n}{2\tau} + \frac{1}{2\tau^2} \sum_{k=1}^n (x_k - \mu)^2 = 0
$$

Multiplying by $2\tau^2$:

$$
-n\tau + \sum_{k=1}^n (x_k - \mu)^2 = 0
$$

Substituting $\hat{\mu}$ for $\mu$ and $\tau = \sigma^2$:

$$
\hat{\sigma}^2 = \frac{1}{n} \sum_{k=1}^n (x_k - \hat{\mu})^2
$$

**Result:** The MLE divides by $n$, not by $n-1$. The quantity $\hat{\sigma}^2$ is therefore
the **biased** version of the sample variance; the unbiased estimator is
$s^2 = \frac{1}{n-1}\sum_k (x_k - \hat{\mu})^2$ (see Further Study).

For $\mathcal D=\{2,3,3,4,8\}$, the sample mean is $\hat\mu=4$. Thus

$
\hat\sigma^2_{MLE}=\frac{4+1+1+0+16}{5}=4.4,
\qquad s^2=\frac{22}{4}=5.5.
$

The estimators use the same squared deviations; only the denominator differs.

**Existence caveat.** If all observations are identical, the likelihood increases without bound
as $\sigma^2\downarrow0$. Hence no MLE exists in the interior parameter space $\sigma^2>0$;
the formal boundary value is zero.

---

## 4. Extension to the Multivariate Gaussian 

In Pattern Classification, features are typically vectors $\mathbf{x} \in \mathbb{R}^d$. The univariate derivation extends naturally to the **Multivariate Gaussian Distribution**.

### 4.1 Density Function

$$p(\mathbf{x} | \boldsymbol{\mu}, \boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{d/2} |\boldsymbol{\Sigma}|^{1/2}} \exp\left( -\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu}) \right)$$

### 4.2 MLE Estimates

The log-likelihood is the vector version of the expression in Section 3.3:

$$
\ell(\boldsymbol{\mu}, \boldsymbol{\Sigma})
= -\frac{nd}{2} \log(2\pi) - \frac{n}{2} \log |\boldsymbol{\Sigma}|
  - \frac{1}{2} \sum_{k=1}^n (\mathbf{x}_k - \boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1} (\mathbf{x}_k - \boldsymbol{\mu}).
$$

Because $\boldsymbol{\Sigma}^{-1}$ is symmetric, the gradient of the quadratic form with
respect to $\boldsymbol{\mu}$ is
$-2\boldsymbol{\Sigma}^{-1}(\mathbf{x}_k-\boldsymbol{\mu})$. The two score equations are

$$
\frac{\partial \ell}{\partial \boldsymbol{\mu}}
= \sum_{k=1}^n \boldsymbol{\Sigma}^{-1} (\mathbf{x}_k - \boldsymbol{\mu})
= \mathbf{0},
\qquad
\frac{\partial \ell}{\partial \boldsymbol{\Sigma}}
= -\frac{n}{2} \boldsymbol{\Sigma}^{-1}
  + \frac{1}{2} \boldsymbol{\Sigma}^{-1}
    \left[ \sum_{k=1}^n (\mathbf{x}_k - \boldsymbol{\mu})(\mathbf{x}_k - \boldsymbol{\mu})^T \right]
    \boldsymbol{\Sigma}^{-1}
= \mathbf{0}.
$$

The first equation gives the mean vector, and substituting it into the second gives the
covariance matrix:

1.  **Mean Vector ($\boldsymbol{\mu}$):**

    $$ \hat{\boldsymbol{\mu}} = \frac{1}{n} \sum_{k=1}^n \mathbf{x}_k $$

    The MLE is the sample mean vector.

2.  **Covariance Matrix ($\boldsymbol{\Sigma}$):**

    $$ \hat{\boldsymbol{\Sigma}} = \frac{1}{n} \sum_{k=1}^n (\mathbf{x}_k - \hat{\boldsymbol{\mu}})(\mathbf{x}_k - \hat{\boldsymbol{\mu}})^T $$

    The MLE is the sample covariance matrix, again with denominator $n$.

### Why is each outer product rank one?

A key matrix in the covariance estimate is the **outer product**
$\mathbf{z}\mathbf{z}^{T}$, where $\mathbf{z}=\mathbf{x}_k-\hat{\boldsymbol\mu}$ is a
$d$-dimensional centred observation. This matrix has rank at most one because every column
is a scalar multiple of the same vector $\mathbf{z}$.

For example, if $\mathbf{z}=(2,3)^T$, then

$$
\mathbf{z}\mathbf{z}^{T}
=\begin{bmatrix}4&6\\6&9\end{bmatrix},
$$

whose second column is $3/2$ times the first; its determinant is $36-36=0$, so its rank is
one (unless $\mathbf z=\mathbf0$, when the rank is zero). The covariance estimate is a sum of
these rank-one matrices. A sum of rank-one matrices can have higher rank, because the centred
observations may point in different directions. However, the centred observations satisfy
$\sum_k\mathbf z_k=\mathbf0$, so at most $n-1$ of them can be linearly independent. This gives
$\operatorname{rank}(\hat{\boldsymbol\Sigma})\leq\min(n-1,d)$.

### 4.3 Singularity and non-existence of the full-covariance MLE

The centred observations satisfy $\sum_{k=1}^n(\mathbf{x}_k-\hat{\boldsymbol\mu})=\mathbf0$,
so they span a space of dimension at most $n-1$. Consequently,

$\operatorname{rank}(\hat{\boldsymbol\Sigma})\leq\min(n-1,d).$

For example, with $n=3$ observations and $d=5$ features, the covariance is a $5\times5$
matrix but its rank is at most $2$. At least three eigenvalues must therefore be zero. The
observations occupy at most a two-dimensional subspace after centring, even though each
observation has five coordinates. The condition $n>d$ only makes full rank possible; it does
not guarantee it, because linearly dependent features can still make the covariance singular.


In particular, when $n\leq d$, the sample covariance is necessarily singular. It is also
singular when features are linearly dependent, even if $n>d$. In these cases its inverse does
not exist, so the ordinary full-covariance Gaussian likelihood and Mahalanobis quadratic form
cannot be evaluated using this estimate. More fundamentally, with an unrestricted covariance
matrix and too few observations, a variance direction can be made arbitrarily small while
remaining orthogonal to the centred observations. The Gaussian density then becomes
arbitrarily concentrated around the observed data, and the likelihood can grow without bound.
Thus this is not only a numerical inversion problem: a finite unconstrained full-covariance
MLE may fail to exist. Common remedies include:

*  reduce the dimension first (for example, with PCA or feature selection);
*  regularise the covariance estimate, for example with shrinkage
   $\hat\Sigma_{shrink}=(1-\alpha)\hat\Sigma+\alpha T$, where $T$ is a well-conditioned
target such as a scaled identity matrix.

Scikit-Learn's `LinearDiscriminantAnalysis` supports covariance shrinkage with the `lsqr` or
`eigen` solver when enabled; the default `svd` solver does not use this option. Adding
$\lambda I$ is a simple ridge-style regularisation, but is not identical to every shrinkage
estimator.


## 5. A worked example and the route to classification

Consider three two-dimensional observations

$$
\mathbf{x}_1=\begin{bmatrix}1\\2\end{bmatrix},\quad
\mathbf{x}_2=\begin{bmatrix}2\\3\end{bmatrix},\quad
\mathbf{x}_3=\begin{bmatrix}3\\4\end{bmatrix}.
$$

Their mean is $\bar{\mathbf{x}}=(2,3)^\top$. The centred observations are
$(-1,-1)^\top$, $(0,0)^\top$ and $(1,1)^\top$. Their outer products sum to

$$
\sum_{k=1}^{3}(\mathbf{x}_k-\bar{\mathbf{x}})
(\mathbf{x}_k-\bar{\mathbf{x}})^\top
=\begin{bmatrix}2&2\\2&2\end{bmatrix}.
$$

Therefore,

$$
\hat{\boldsymbol\Sigma}_{\mathrm{MLE}}
=\begin{bmatrix}2/3&2/3\\2/3&2/3\end{bmatrix}.
$$

Its determinant is zero: the two features move together perfectly and the observations lie
on a line. This small example illustrates why the outer product is the natural multivariate analogue of a squared deviation.

### Returning to the classification problem

For each class $\omega_j$, estimate its parameters using only the training observations
belonging to that class:

$$
\hat{\boldsymbol\mu}_j
=\frac1{n_j}\sum_{k:y_k=j}\mathbf{x}_k,\qquad
\hat{\boldsymbol\Sigma}_j
=\frac1{n_j}\sum_{k:y_k=j}
(\mathbf{x}_k-\hat{\boldsymbol\mu}_j)
(\mathbf{x}_k-\hat{\boldsymbol\mu}_j)^\top.
$$

Substitute these estimates into the Gaussian class-conditional density and then into Bayes'
rule. This is a **plug-in classifier**: it treats estimated parameters as if they were the
true parameters, rather than fully propagating uncertainty about them.

The covariance assumptions distinguish three models:

* **Gaussian naive Bayes:** each class has a diagonal covariance matrix. It estimates
  feature-wise variances but ignores within-class correlations.
* **LDA:** all classes share one covariance matrix, which may be non-diagonal. The common
  quadratic terms cancel, giving linear decision boundaries.
* **QDA:** each class has its own covariance matrix. The quadratic terms generally remain,
  giving quadratic decision boundaries.

The next notebook, [Bayesian Decision Theory](Bayesian-Decision-Theory.ipynb), derives these
decision rules and explains their geometry.


---

## 6. Summary

The Maximum Likelihood Estimation method provides a principled approach to learning parameters for probabilistic models in machine learning.

### Key Takeaways

*   **Likelihood vs. Probability:** We maximize the likelihood of the *data* given the *parameters*, not the probability of the *parameters* given the *data*.
*   **Log-Likelihood:** Transforming to the log-domain converts products to sums, simplifying optimization.
*   **Univariate Results:**
    *   $\hat{\mu} = \frac{1}{n}\sum_k x_k$, the sample mean (unbiased);
    *   $\hat{\sigma}^2 = \frac{1}{n}\sum_k (x_k - \hat{\mu})^2$, the biased estimate of the
        variance (the unbiased sample variance divides by $n-1$).
*   **Relevance to Classification:** These estimates are the building blocks for Linear Discriminant Analysis (LDA) and other Gaussian-based classifiers discussed later in the course.


---

## 7. Further study: statistical properties

While MLE is a powerful tool, Duda, Hart, and Stork highlight several important
characteristics of these estimates, particularly in the context of classification:

1.  **Bias:**
    *   The estimate for the mean $\hat{\mu}$ is **unbiased**.
    *   The estimate for the variance $\hat{\sigma}^2$ (and $\hat{\boldsymbol{\Sigma}}$) is **biased**. It systematically underestimates the true variance because it uses $n$ instead of $n-1$ in the denominator.
    *   In the multivariate case, $\mathbb E[\hat{\boldsymbol\Sigma}_{\mathrm{MLE}}]=\frac{n-1}{n}\boldsymbol\Sigma$ under i.i.d. sampling.
    *   *Unbiased estimator:* $s^2 = \frac{1}{n-1} \sum (x_k - \hat{\mu})^2$. However, for large $n$, the difference is negligible.

2.  **Consistency:**
    *   As the number of samples $n \to \infty$, the MLE estimates converge to the true parameter values.

3.  **Invariance:**
    *   If $\hat{\theta}$ is the MLE of $\theta$, then for any function $g(\theta)$, the MLE of $g(\theta)$ is $g(\hat{\theta})$.

4.  **Sensitivity to Outliers:**
    *   Because Gaussian MLE uses squared deviations, outliers can strongly affect the estimates. For example, replacing 8 by 80 in $\{2,3,3,4,8\}$ changes the sample mean from 4 to 18.4 and greatly increases the estimated variance. Robust estimators use different objectives or distributional assumptions.




### 7.5 MLE versus maximum a posteriori estimation

MLE uses the likelihood alone:

$
\hat\theta_{\mathrm{MLE}}
=\arg\max_\theta p(\mathcal D\mid\theta).
$

Maximum a posteriori (MAP) estimation also uses a prior distribution over the unknown
parameter:

$
\hat\theta_{\mathrm{MAP}}
=\arg\max_\theta p(\theta\mid\mathcal D)
=\arg\max_\theta p(\mathcal D\mid\theta)p(\theta).
$

The evidence $p(\mathcal D)$ is constant with respect to $\theta$ and is omitted from the
optimisation. A prior can regularise an estimate. MAP is not automatically identical to MLE:
a uniform prior over an unbounded parameter space is generally not a proper probability
distribution.

Also distinguish parameter estimation from decision-making. A plug-in classifier first uses
MLE or MAP to estimate model parameters and then applies a decision rule. A fully Bayesian
predictive classifier instead averages predictions over parameter uncertainty.


---

## 8. Further connections: models studied later

MLE is not limited to simple Gaussian classification. It is the foundational engine for many advanced models we will cover later:

*   **Principal Component Analysis (PCA):** The precise likelihood connection is through
    **Probabilistic PCA (PPCA)**. PPCA assumes a latent-variable Gaussian model with isotropic
    noise covariance; its maximum-likelihood solution spans the principal subspace of the
    sample covariance. This is a particular probabilistic model, not a claim that every
    formulation of ordinary PCA is simply an unconstrained Gaussian MLE.
*   **Gaussian Mixture Models (GMM):** Extends single Gaussians to mixtures. MLE is used, but requires the **EM Algorithm** (Expectation-Maximization) for iterative solution.
*   **Hidden Markov Models (HMM):** Parameters (transition and emission probabilities) are estimated by MLE with the **Baum–Welch algorithm**, an EM variant that uses the forward–backward recursions to compute the expected counts.

---



## References

{cite}`Duda2000`

Duda, R. O., Hart, P. E., & Stork, D. G. (2000). *Pattern Classification* (2nd ed.).
Wiley-Interscience, chapter 3.
