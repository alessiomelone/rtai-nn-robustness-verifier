# Overview of Formula Specifications

This document provides an overview of the formulas used in the verification specifications.

At a high level, **every formula** is split into two parts, joined by a conjunction (`∧`):

\[
\text{Formula} = (\text{First Clause}) ∧ (\text{Second Clause})
\]

---

## Example Formula

\[
(||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.5 ∧ x[5:7] = x*{orig}[5:7] ∧ x[7:9] = x*{orig}[7:9] ∧ x[9:11] = x*{orig}[9:11] ∧ x[11:14] = x*{orig}[11:14]) ∧ ||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.1105
\]

---

## Clause Descriptions

### **First Clause**

\[
||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.5 ∧ x[5:7] = x*{orig}[5:7] ∧ x[7:9] = x*{orig}[7:9] ∧ x[9:11] = x*{orig}[9:11] ∧ x[11:14] = x*{orig}[11:14]
\]

This clause establishes **global bounds** for the input features. Specifically:

- It enforces an **upper bound** on the L-infinity norm of the difference between `x` and `x_orig` for **continuous features**.
- It imposes **equality constraints** on most of the **categorical features**.

These constraints:

- Always hold true for the given formula.
- Allow for significantly faster MILP solving times.
- Yield more useful and tighter bounds in verification.

---

### **Second Clause**

\[
||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.1105
\]

This clause defines the **actual property** to be verified.  
Typically, it narrows down a specific subset of the input space, often refining constraints on continuous features.

---

## Formula Design Principles

Across all levels, formulas adhere to these conventions:

- **L-infinity norms** for continuous features.
- **Equalities** for categorical features.
- **Conjunctions (`∧`)** and **disjunctions (`∨`)** as the only logical operators.
- Comparison operators limited to `≤`, `<`, `=`, `≥`, `>`. Comparisons are either to other variables or to constant floats.
- Arithmetic limited to addition and subtraction.
- The only variables used are the input features `x` and their original values `x_orig`.
- Indexes specify feature subsets, e.g., `x[0:5]` refers to continuous features 0 through 4. The parser supports Python-like slicing, i.e. `x[start:end]` includes features from `start` to `end-1`. start and end can be omitted to indicate the beginning or end of the vector.
- For your convenience we will always split categoricals and continuous features into separate, contiguous blocks (in the formula). For example assume continuous features are indexed `0` to `4` and we have 2 categoricals with 3 and 4 possible values respectively. Then the full feature vector will be indexed as follows:
  - Continuous features: `x[0]` to `x[4]` -> x[0:5]
  - Categorical feature 1: `x[5]` to `x[7]` -> x[5:8]
  - Categorical feature 2: `x[8]` to `x[11]` -> x[8:12]
  - Thus the full feature vector `x` has length 12 and the first clause will typically look like:
  - `(||x[0:5] - x_orig[0:5]||_inf ≤ some_value ∧ x[5:8] = x_orig[5:8] ∧ x[8:12] = x_orig[8:12])`
- A consistent structure:
  - The **first clause** provides global bounds.
  - The **second clause** defines the specific refinement property to verify.

---

## Levels of Formulas

### **Level 1 — Basic Continuous Constraints**

**Structure:**

- The second clause applies an L-infinity norm constraint over **all continuous features**.
- All categorical features remain fixed (equal to `x_orig`).

**Example:**

\[
(||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.5 ∧ x[5:7] = x*{orig}[5:7] ∧ x[7:9] = x*{orig}[7:9] ∧ x[9:11] = x*{orig}[9:11] ∧ x[11:14] = x*{orig}[11:14]) ∧ ||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.1105
\]

**Interpretation:**  
Level 1 formulas serve as basic setup, applying uniform perturbation bounds on all continuous inputs while keeping categorical features unchanged. This is similar to classic robustness verification scenarios.

---

### **Level 2 — Subset-Based Continuous Constraints**

**Structure:**

- The second clause constrains **only a subset** of continuous features.
- Remaining features are fixed to their original values.

**Example:**

\[
(||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.5 ∧ x[5:7] = x*{orig}[5:7] ∧ x[7:9] = x*{orig}[7:9] ∧ x[9:11] = x*{orig}[9:11] ∧ x[11:14] = x*{orig}[11:14]) ∧ x[1:5] = x*{orig}[1:5] ∧ ||x[0:1] - x*{orig}[0:1]||\_{\infty} ≤ 0.123
\]

**Interpretation:**  
Very similar to Level 1, but with more flexibility in choosing which continuous features to perturb. Importantly note that still all continuous features have a bound in the first clause.

---

### **Level 3 — Free Categorical Features**

**Structure:**

- Some categorical features are **no longer fixed** to equal `x_orig` in the first clause.
- This allows exploration of variability in categorical dimensions.

**Example:**

\[
(||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.5 ∧ x[5:7] = x*{orig}[5:7] ∧ x[7:9] = x*{orig}[7:9] ∧ x[9:11] = x*{orig}[9:11]) ∧ ||x[1:5] - x*{orig}[1:5]||\_{\infty} ≤ 0.2177
\]

**Interpretation:**  
Level 3 introduces categorical features to change, allowing a more expressive search space while maintaining controlled numerical bounds.

---

### **Level 4 — Disjunctive Continuous Constraints**

**Structure:**

- The second clause introduces **disjunctions (`∨`)**, combining multiple constraint sets.
- Each disjunct may define distinct subsets of constrained features.

**Example:**

\[
(||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.5 ∧ x[5:7] = x*{orig}[5:7]) ∧ ((x[7:9] = x*{orig}[7:9] ∧ ||x[1:4] - x*{orig}[1:4]||*{\infty} ≤ 0.1632) ∨ (x[11:14] = x*{orig}[11:14] ∧ ||x[0:3] - x*{orig}[0:3]||_{\infty} ≤ 0.1298) ∨ (||x[1:4] - x_{orig}[1:4]||_{\infty} ≤ 0.1736 ∧ x[9:11] = x_{orig}[9:11]))
\]

**Interpretation:**  
Level 4 captures **conditional or scenario-based behaviors**, where multiple alternative conditions define potential equality. This allows representing piecewise or region-specific robustness/fairness.

---

### **Level 5 — Feature-Dependent Disjunctions**

**Structure:**

- Disjunctions in the second clause are based on specific **continuous feature thresholds**.
- Each branch corresponds to a conditional region defined by one or more feature values.

**Example:**

\[
(||x[0:5] - x*{orig}[0:5]||*{\infty} ≤ 0.5 ∧ x[5:7] = x*{orig}[5:7] ∧ x[11:14] = x*{orig}[11:14]) ∧ ((x[3] < -0.503684 ∧ x[7:9] = x*{orig}[7:9] ∧ x[9:11] = x*{orig}[9:11]) ∨ ((x[3] ≥ -0.503684 ∧ x[3] < -0.0953203) ∧ ||x[0:2] - x*{orig}[0:2]||*{\infty} ≤ 0.2 ∧ x[1:4] = x*{orig}[1:4]) ∨ (x[3] ≥ -0.0953203 ∧ ||x[2:5] - x*{orig}[2:5]||\_{\infty} ≤ 0.2))
\]

**Interpretation:**  
Level 5 represents **piecewise, feature-conditioned properties**, allowing dynamic constraints depending on the value of specific continuous inputs.
