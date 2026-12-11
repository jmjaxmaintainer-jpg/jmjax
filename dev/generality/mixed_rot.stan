// dev/generality/mixed_rot.stan - the two mixed models of Table 2 in Stan,
// unrotated (k = 0) or with the rotation (k > 0), with Table 2's priors.
//
// Non-centred random effects b = B_std L', L = diag(sigma_b) Lc. With the
// rotation, B_std = H [U; V], where H = H_1 ... H_k is the product of k
// Householder reflections whose first k columns span the absorbable
// directions (computed in R by dev/generality/mixed_models.py's
// absorbable_basis / householder_reflectors). U [k, q] and V [N-k, q] are
// iid N(0, 1), so B_std is iid N(0, 1) either way: the posterior is
// unchanged (Proposition 1); only the coordinates the sampler moves in differ.
data {
  int<lower=1> n;                       // observations
  int<lower=1> N;                       // subjects
  int<lower=1> p;                       // fixed effects
  int<lower=1, upper=2> q;              // random-effect columns
  matrix[n, p] X;
  matrix[n, q] Z;
  array[n] int<lower=1, upper=N> sid;
  int<lower=0, upper=1> gaussian;       // 1: Gaussian LMM; 0: logistic GLMM
  vector[n] y;                          // response (Gaussian)
  array[n] int<lower=0, upper=1> yb;    // response (Bernoulli)
  int<lower=0, upper=N> k;              // number of absorbable directions; 0 = unrotated
  matrix[N, k] Vr;                      // unit Householder vectors
}
parameters {
  vector[p] beta;
  vector<lower=0>[q] sigma_b;
  cholesky_factor_corr[q] Lc;
  matrix[k, q] U;
  matrix[N - k, q] V;
  array[gaussian] real<lower=0> sigma_e;
}
model {
  matrix[N, q] M = append_row(U, V);
  for (j in 1:k) {                      // H M = H_1 (H_2 (... H_k M))
    vector[N] v = col(Vr, k - j + 1);
    M -= 2 * v * (v' * M);
  }
  matrix[N, q] b = M * diag_pre_multiply(sigma_b, Lc)';
  vector[n] eta = X * beta + rows_dot_product(Z, b[sid]);
  beta ~ normal(0, 10);
  sigma_b ~ normal(0, 5);
  Lc ~ lkj_corr_cholesky(2);
  to_vector(U) ~ std_normal();
  to_vector(V) ~ std_normal();
  if (gaussian) {
    sigma_e[1] ~ normal(0, 5);
    y ~ normal(eta, sigma_e[1]);
  } else {
    yb ~ bernoulli_logit(eta);
  }
}
