# Appendix: Risk and Decision Rules in Bayesian Classification

**Mahmood Amintoosi, Fall 2026**

Computer Science Dept, Ferdowsi University of Mashhad

This appendix develops the decision-theoretic part of Bayesian classification in more detail.
The main [Bayesian Decision Theory](Bayesian-Decision-Theory.ipynb) notebook uses the
maximum-posterior rule to derive discriminant functions and study Gaussian decision boundaries.
That rule is optimal when all classification errors have the same cost. Here we generalise it
to situations in which different errors have different consequences.

## 1. From posterior probabilities to actions

After observing a feature vector $\mathbf{x}$, Bayes' theorem gives the posterior probabilities
$P(\omega_j\mid\mathbf{x})$, which quantify our uncertainty about the true class. They do
not, by themselves, determine which action should be taken. A decision also depends on the
consequences of each possible action.

Let $\alpha_1,\ldots,\alpha_a$ denote the available actions. In ordinary classification,
action $\alpha_i$ usually means predicting class $\omega_i$, although other actions are
possible—for example, requesting an additional test or referring a case for human review.
The loss


$$

\lambda(\alpha_i,\omega_j)=\lambda_{ij}

$$


is the cost incurred when action $\alpha_i$ is taken and the true class is $\omega_j$.
The loss matrix has actions in rows and true classes in columns:


$$

\Lambda =
\begin{bmatrix}
\lambda_{11} & \cdots & \lambda_{1c}\\
\vdots & \ddots & \vdots\\
\lambda_{a1} & \cdots & \lambda_{ac}
\end{bmatrix}.

$$


The entries need not be symmetric. For example, predicting that a patient is healthy when
the patient is ill may be much more costly than requesting an unnecessary follow-up test.

## 2. Conditional risk as a conditional expectation

Fix an observation $\mathbf{x}$ and consider one available action $\alpha_i$.
The action is selected by us and is therefore fixed. The true class $\omega$, however,
is still unknown. Conditional on the observed $\mathbf{x}$, it is a discrete random variable
taking values in $\{\omega_1,\ldots,\omega_c\}$, with posterior probabilities


$$

P(\omega=\omega_j\mid\mathbf{x})=P(\omega_j\mid\mathbf{x}).

$$


Consequently, the loss $\lambda(\alpha_i,\omega)$ is also a random variable. For the
fixed action $\alpha_i$, it takes the value $\lambda_{ij}$ whenever the true class is
$\omega_j$.

The **conditional risk** of action $\alpha_i$ is the conditional expectation of this
random loss:


$$

\boxed{
R(\alpha_i\mid\mathbf{x})
=
\mathbb{E}\!\left[
\lambda(\alpha_i,\omega)\mid\mathbf{x}
\right].
}

$$


Because the true class is discrete, expanding the conditional expectation gives


$$

\boxed{
R(\alpha_i\mid\mathbf{x})
=
\sum_{j=1}^{c}\lambda_{ij}P(\omega_j\mid\mathbf{x}).
}

$$


The expectation is taken with respect to the **posterior distribution**, not the prior
distribution. The observation has already been received, so the decision must use the
updated probabilities. Each term is the loss incurred if class $\omega_j$ is true,
weighted by the posterior probability of that class.

Notice that $R(\alpha_i\mid\mathbf{x})$ is a function of $\mathbf{x}$, not a fixed
number. A different observation generally produces different posterior probabilities and
therefore different conditional risks.

## 3. The Bayes decision rule

The Bayes decision rule chooses an action with the smallest conditional risk:


$$

\boxed{
\alpha^*(\mathbf{x})
\in
\arg\min_{\alpha_i}R(\alpha_i\mid\mathbf{x}).
}

$$


Equivalently, it minimises


$$

\sum_{j=1}^{c}\lambda_{ij}P(\omega_j\mid\mathbf{x})

$$


over all available actions. This separates two tasks:
- **Inference:** determine the posterior probability of each possible class.
- **Decision:** combine those probabilities with the consequences of the available actions
  and select an action with minimum expected loss.

Thus, the most probable class is not necessarily the optimal decision. It is optimal
under a particular loss function, as shown next.

## 4. Zero-one loss and minimum-error-rate classification

The standard minimum-error-rate objective is represented by **zero-one loss**:


$$

\lambda(\alpha_i,\omega_j)=
\begin{cases}
0, & i=j,\\
1, & i\ne j.
\end{cases}

$$


A correct classification has zero loss, and every incorrect classification has unit loss.
If action $\alpha_i$ means predicting class $\omega_i$, its conditional risk is


$$

\begin{aligned}
R(\alpha_i\mid\mathbf{x})
&=\sum_{j=1}^{c}\lambda(\alpha_i,\omega_j)P(\omega_j\mid\mathbf{x})\\
&=\sum_{j\ne i}P(\omega_j\mid\mathbf{x})\\
&=1-P(\omega_i\mid\mathbf{x}).
\end{aligned}

$$


Therefore,


$$

\arg\min_i R(\alpha_i\mid\mathbf{x})
=
\arg\max_i P(\omega_i\mid\mathbf{x}).

$$


The minimum-error-rate rule is consequently


$$

\boxed{
\text{Choose }\omega_i
\quad\text{if}\quad
P(\omega_i\mid\mathbf{x})\ge P(\omega_j\mid\mathbf{x})
\quad\text{for all }j.
}

$$


If several classes tie for the largest posterior, their actions have equal minimum risk.
For two classes, equality defines the decision boundary. The conditional probability of
error under this rule is


$$

P(\text{error}\mid\mathbf{x})
=
1-\max_jP(\omega_j\mid\mathbf{x}).

$$


Averaging this conditional error probability over the marginal distribution of
$\mathbf{x}$ gives the overall probability of classification error.

## 5. Likelihood-ratio rules for two classes

For two classes, posterior odds can be expressed as the product of a likelihood ratio and
prior odds:


$$

\frac{P(\omega_1\mid\mathbf{x})}{P(\omega_2\mid\mathbf{x})}
=
\frac{p(\mathbf{x}\mid\omega_1)}{p(\mathbf{x}\mid\omega_2)}
\frac{P(\omega_1)}{P(\omega_2)}.

$$


Under zero-one loss, choose $\omega_1$ when the posterior odds exceed one. Equivalently,


$$

\frac{p(\mathbf{x}\mid\omega_1)}{p(\mathbf{x}\mid\omega_2)}
>
\theta_a,
\qquad
\theta_a=\frac{P(\omega_2)}{P(\omega_1)}.

$$


The threshold is not necessarily one; it equals one only when the class priors are equal.

### 5.1 General binary loss

Suppose $\alpha_1$ means predicting $\omega_1$ and $\alpha_2$ means predicting
$\omega_2$. Choose $\alpha_1$ when


$$

\lambda_{11}P(\omega_1\mid\mathbf{x})
+\lambda_{12}P(\omega_2\mid\mathbf{x})
<
\lambda_{21}P(\omega_1\mid\mathbf{x})
+\lambda_{22}P(\omega_2\mid\mathbf{x}).

$$


When correct decisions have zero loss and both error costs are positive, this becomes


$$

\boxed{
\frac{p(\mathbf{x}\mid\omega_1)}{p(\mathbf{x}\mid\omega_2)}
>
\theta,\qquad
\theta=
\frac{\lambda_{12}}{\lambda_{21}}
\frac{P(\omega_2)}{P(\omega_1)}.
}

$$


Here $\lambda_{12}$ is the cost of predicting $\omega_1$ when the truth is
$\omega_2$ (a false positive if $\omega_1$ is the positive class), whereas
$\lambda_{21}$ is the cost of predicting $\omega_2$ when the truth is
$\omega_1$ (a false negative). Increasing $\lambda_{12}$ raises the threshold and
makes us more reluctant to predict $\omega_1$; increasing $\lambda_{21}$ lowers it.

Figure 2.3 illustrates this threshold interpretation. Increasing the cost of assigning a
true $\omega_2$ observation to $\omega_1$ raises the threshold and shrinks the region
assigned to $\omega_1$.

![](img/Duda-Figure-2.3.png)

**Figure 2.3 (Duda et al.):** Likelihood ratio
$p(\mathbf{x}\mid\omega_1)/p(\mathbf{x}\mid\omega_2)$ and decision thresholds induced by
different loss functions. The prior probabilities are held fixed; changing the relative error
costs changes the threshold and hence the decision regions.

### 5.2 Unequal costs: a binary screening example

Suppose $\omega_1$ denotes disease and $\omega_2$ denotes no disease. A false positive
costs $1$, a false negative costs $10$, and correct decisions have zero loss:


$$

\Lambda=
\begin{array}{c|cc}
 & \omega_1\;(\text{disease}) & \omega_2\;(\text{no disease})\\ \hline
\alpha_1\;(\text{predict positive}) & 0 & 1\\
\alpha_2\;(\text{predict negative}) & 10 & 0
\end{array}.

$$


Let $p=P(\omega_1\mid\mathbf{x})$. The conditional risks are


$$

R(\alpha_1\mid\mathbf{x})=1-p,
\qquad
R(\alpha_2\mid\mathbf{x})=10p.

$$


We predict positive when


$$

1-p<10p
\quad\Longleftrightarrow\quad
\boxed{P(\omega_1\mid\mathbf{x})>\frac{1}{11}\approx0.091.}

$$


Under zero-one loss, the threshold would be $0.5$. The lower threshold is reasonable:
missing a disease case is ten times as costly as a false alarm. The equivalent likelihood-ratio
threshold is $\theta=1/10$ when the class priors are equal; with unequal priors it is
$\theta=(1/10)P(\omega_2)/P(\omega_1)$.

This example shows why a classifier's decision threshold should not automatically be fixed
at $0.5$. The appropriate threshold depends on both prior probabilities and the
consequences of errors. Loss values should be justified by the application.

## 6. A multiclass example with an asymmetric loss matrix

Consider three classes $\omega_1,\omega_2,\omega_3$ and three actions
$\alpha_1,\alpha_2,\alpha_3$, where action $\alpha_i$ means predicting class
$\omega_i$. Let


$$

\Lambda=
\begin{array}{c|ccc}
 & \omega_1 & \omega_2 & \omega_3\\ \hline
\alpha_1 & 0 & 4 & 10\\
\alpha_2 & 6 & 0 & 5\\
\alpha_3 & 10 & 8 & 0
\end{array}.

$$


Suppose the posterior probabilities after observing $\mathbf{x}$ are


$$

P(\omega_1\mid\mathbf{x})=0.40,\qquad
P(\omega_2\mid\mathbf{x})=0.35,\qquad
P(\omega_3\mid\mathbf{x})=0.25.

$$


The conditional risk of each action is the weighted sum of the corresponding row.

For action $\alpha_1$,


$$

\begin{aligned}
R(\alpha_1\mid\mathbf{x})
&=0(0.40)+4(0.35)+10(0.25)\\
&=0+1.40+2.50=3.90.
\end{aligned}

$$


For action $\alpha_2$,


$$

\begin{aligned}
R(\alpha_2\mid\mathbf{x})
&=6(0.40)+0(0.35)+5(0.25)\\
&=2.40+0+1.25=3.65.
\end{aligned}

$$


For action $\alpha_3$,


$$

\begin{aligned}
R(\alpha_3\mid\mathbf{x})
&=10(0.40)+8(0.35)+0(0.25)\\
&=4.00+2.80+0=6.80.
\end{aligned}

$$


The risks are


$$

\begin{array}{c|ccc}
\text{Action} & \alpha_1 & \alpha_2 & \alpha_3\\ \hline
R(\alpha_i\mid\mathbf{x}) & 3.90 & 3.65 & 6.80
\end{array}.

$$


The Bayes rule therefore chooses


$$

\boxed{\alpha_2,\qquad 3.65<3.90<6.80.}

$$


This is a key distinction: $\omega_1$ has the largest posterior probability ($0.40$),
but $\alpha_2$ is the optimal action under this loss matrix. The most probable class
and the minimum-risk action differ because the consequences of the possible errors are
unequal.

### 6.1 Comparison with zero-one loss

Under zero-one loss,


$$

R_{01}(\alpha_i\mid\mathbf{x})
=1-P(\omega_i\mid\mathbf{x}).

$$


Thus,


$$

R_{01}(\alpha_1\mid\mathbf{x})=0.60,\qquad
R_{01}(\alpha_2\mid\mathbf{x})=0.65,\qquad
R_{01}(\alpha_3\mid\mathbf{x})=0.75.

$$


The zero-one rule chooses $\alpha_1$, the class with the largest posterior. The
asymmetric loss matrix instead chooses $\alpha_2$. Therefore, **the loss matrix can
change the decision even when the posterior probabilities remain exactly the same**.

There is no general requirement that one posterior probability exceed $0.5$ before a
multiclass decision can be made. The Bayes rule compares the conditional risks of all
available actions; it does not rely on an arbitrary fixed posterior threshold.

## 7. Decision boundaries and overall risk

For a fixed observation, the optimal action is the one with the smallest conditional risk.
As $\mathbf{x}$ varies, posterior probabilities and conditional risks vary as well.
A boundary between two decision regions consists of points at which the corresponding
actions have equal conditional risk:


$$

R(\alpha_i\mid\mathbf{x})=R(\alpha_j\mid\mathbf{x}).

$$


An action is selected only when its risk is no greater than that of every other action.
Thus, equality between two risks describes a candidate boundary; parts of that equality
set may be hidden by a third action with even smaller risk.

Conditional risk is the relevant quantity for deciding what to do after a particular
observation. One can also average it over the marginal distribution of $\mathbf{x}$ to
obtain the overall risk of a fixed decision rule $\delta$:


$$

R(\delta)
=
\mathbb{E}_{\mathbf{X}}
\left[
R(\delta(\mathbf{X})\mid\mathbf{X})
\right].

$$


The conditional formulation is pointwise: for each observed $\mathbf{x}$, choose an action
that minimises conditional risk. This also minimises overall expected loss when the same
model and loss function are used.

## 8. Key takeaways

- Posterior probabilities quantify uncertainty about the true class; a loss function specifies
  the consequences of each action.
- Conditional risk is the posterior expectation of the loss:
  $R(\alpha_i\mid\mathbf{x})=\sum_j\lambda_{ij}P(\omega_j\mid\mathbf{x})$.
- The Bayes decision rule selects an action with minimum conditional risk.
- Under zero-one loss, minimum risk is equivalent to maximum posterior probability and hence
  to minimum-error-rate classification.
- With unequal error costs, the most probable class need not be the optimal action.
- Decision boundaries are determined by equality of the relevant conditional risks.

## References

Duda, R. O., Hart, P. E., & Stork, D. G. (2000). *Pattern Classification* (2nd ed.).
Wiley-Interscience, chapter 2.
