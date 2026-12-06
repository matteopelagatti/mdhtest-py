# =============================================================================
# Verified R reference implementation of the numerical core of mdhtest.
#
# Every function here reproduces the Python reference used in the paper
# (dev/reference/python) to machine precision on the golden cases in
# dev/golden/golden_values.csv (checked by dev/golden/verify_golden.R).
# It is NOT the package API: it is the numerical engine that the package
# functions should wrap (see dev/SPEC.md). Base R + splines + stats only.
# =============================================================================

# ---------------------------------------------------------------- helpers ----

# Normalised ranks (empirical copula transform), mid-ranks for ties.
ranks01 <- function(x) rank(x, ties.method = "average") / (length(x) + 1)

# Cubic B-spline basis on [0, 1] with k columns: k - 3 equally spaced interior
# knots, boundary knots 0 and 1, first basis function dropped so that
# span{1, basis} is the spline space. For k = 3: cubic polynomials.
bs01 <- function(u, k = 3) {
  stopifnot(k >= 3)
  n_int <- k - 3
  inner <- if (n_int > 0) seq(0, 1, length.out = n_int + 2)[-c(1, n_int + 2)] else numeric(0)
  knots <- c(rep(0, 4), inner, rep(1, 4))
  u <- pmin(pmax(u, 0), 1)
  B <- splines::splineDesign(knots, x = u, ord = 4, outer.ok = TRUE)
  B[, -1, drop = FALSE]
}

# Orthonormal shifted Legendre polynomial of degree m on [0, 1]:
# P_m(u) = sqrt(2m + 1) * Legendre_m(2u - 1); P_0 = 1.
leg01 <- function(u, m) {
  if (m == 0) return(rep(1, length(u)))
  x <- 2 * u - 1
  p0 <- rep(1, length(x)); p1 <- x
  if (m > 1) for (n in 1:(m - 1)) {
    p2 <- ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
    p0 <- p1; p1 <- p2
  }
  sqrt(2 * m + 1) * p1
}

default_lags <- function(T) seq_len(max(1L, floor(T^0.3)))

# Response y_t, t = M+1..T, and matrix of lagged values (one column per lag).
lag_matrix <- function(y, lags) {
  M <- max(lags); T <- length(y)
  list(y = y[(M + 1):T],
       Z = sapply(lags, function(l) y[(M + 1 - l):(T - l)]),
       M = M)
}

# Design matrix with intercept in column 1 (paper Section 2.3).
#   additive   (A):  b(U_1), ..., b(U_p)
#   tensor     (T):  additive + all pairwise products of the additive columns
#                    (including products of two columns of the same lag)
#   cross      (Tx): additive + products of columns of different lags only
#   projection (R):  b(rank(beta_j' U)), j = 1..q, directions beta (p x q)
mdh_design_matrix <- function(Z, design = "additive", k = 3, directions = NULL) {
  Z <- as.matrix(Z); N <- nrow(Z); p <- ncol(Z)
  U <- apply(Z, 2, ranks01)
  if (!is.matrix(U)) U <- matrix(U, ncol = p)
  if (design == "projection") {
    P <- U %*% directions
    blocks <- lapply(seq_len(ncol(P)), function(j) bs01(ranks01(P[, j]), k))
    return(cbind(1, do.call(cbind, blocks)))
  }
  blocks <- lapply(seq_len(p), function(i) bs01(U[, i], k))
  base <- do.call(cbind, blocks)
  if (design == "additive" || (design == "cross" && p == 1))
    return(cbind(1, base))
  if (design == "tensor") {
    if (ncol(base) < 2) return(cbind(1, base))
    ij <- which(upper.tri(diag(ncol(base))), arr.ind = TRUE)
    ij <- ij[order(ij[, 1], ij[, 2]), , drop = FALSE]          # row-major: (1,2),(1,3),...
    return(cbind(1, base, base[, ij[, 1], drop = FALSE] * base[, ij[, 2], drop = FALSE]))
  }
  if (design == "cross") {
    inter <- list()
    for (a in seq_len(p - 1)) for (b in (a + 1):p) {
      Ba <- blocks[[a]]; Bb <- blocks[[b]]
      # column order: for each column i of Ba, all columns j of Bb (as numpy reshape)
      inter[[length(inter) + 1]] <- do.call(cbind, lapply(seq_len(ncol(Ba)),
                                            function(i) Ba[, i] * Bb))
    }
    return(cbind(1, base, do.call(cbind, inter)))
  }
  stop("unknown design")
}

# Orthonormal basis of the column space (rank-revealing).
orth_basis <- function(X, tol = 1e-10) {
  s <- svd(X)
  s$u[, s$d > tol * s$d[1], drop = FALSE]
}

# Orthonormal basis of the orthogonal complement of the unit vector a in R^r.
complement_basis <- function(a) {
  r <- length(a)
  svd(diag(r) - tcrossprod(a))$u[, seq_len(r - 1), drop = FALSE]
}

# ------------------------------------------------- regression test (Sec. 2) ----
# yv: response (t = M+1..T); X: design with intercept; null "zero" (H0^(0)) or
# "mean" (H0^(mu)); V: B x N matrix of bootstrap weights (Rademacher) or NULL.
# Returns statistics, asymptotic p-values and bootstrap p-values.
reg_core <- function(yv, X, null = c("zero", "mean"), V = NULL, wald_boot = TRUE) {
  null <- match.arg(null)
  N <- length(yv)
  Q <- orth_basis(X)
  r <- ncol(Q)
  zero <- null == "zero"
  e0 <- if (zero) yv else yv - mean(yv)
  df0 <- if (zero) N else N - 1
  rss0 <- sum(e0^2)
  proj <- drop(crossprod(Q, yv))
  resid <- yv - drop(Q %*% proj)
  rss1 <- sum(resid^2)
  df1 <- N - r
  d <- df0 - df1
  F <- ((rss0 - rss1) / d) / (rss1 / df1)
  LR <- N * log(rss0 / rss1)
  # tested directions: all of col(X) under H0^(0); its part orthogonal to 1 under H0^(mu)
  if (zero) {
    Qt <- Q
  } else {
    a <- drop(crossprod(Q, rep(1, N))); a <- a / sqrt(sum(a^2))
    Qt <- Q %*% complement_basis(a)
  }
  # HC3 Wald (MacKinnon-White), computed in the orthonormal basis
  h <- pmin(pmax(rowSums(Q^2), 0), 0.9999)
  om2 <- (resid / (1 - h))^2
  S0 <- drop(crossprod(Qt, e0))
  Vq <- crossprod(Qt * sqrt(om2))
  W <- drop(S0 %*% solve(Vq, S0))
  # robust score statistic LM = 1'P_A 1, A = diag(e0) Qt
  Qa <- orth_basis(Qt * e0)
  LM <- sum(colSums(Qa)^2)
  out <- list(N = N, d = d, df1 = df1, F = F, LR = LR, Wald = W, LM = LM,
              p_F_asy = pf(F, d, df1, lower.tail = FALSE),
              p_LR_asy = pchisq(LR, d, lower.tail = FALSE),
              p_Wald_asy_F = pf(W / d, d, df1, lower.tail = FALSE),
              p_Wald_asy_chisq = pchisq(W, d, lower.tail = FALSE),
              p_LM_asy = pchisq(LM, d, lower.tail = FALSE))
  if (!is.null(V)) {
    stopifnot(ncol(V) == N)
    Es <- V * rep(e0, each = nrow(V))                    # rows: v_b * e0
    EQ <- Es %*% Q
    rss0_s <- if (zero) rep(rss0, nrow(V)) else rss0 - rowSums(Es)^2 / N
    rss1_s <- rss0 - rowSums(EQ^2)
    F_s <- ((rss0_s - rss1_s) / d) / (rss1_s / df1)
    LM_s <- rowSums((V %*% Qa)^2)
    out$p_F_boot <- mean(F_s >= F)
    out$p_LM_boot <- mean(LM_s >= LM - 1e-12)
    out$mean_F_boot <- mean(F_s); out$mean_LM_boot <- mean(LM_s)
    if (wald_boot) {
      St <- if (zero) EQ else Es %*% Qt
      Rs <- Es - EQ %*% t(Q)                              # residuals of Y* on X
      W_s <- vapply(seq_len(nrow(V)), function(b) {
        w <- (Rs[b, ] / (1 - h))^2
        Mb <- crossprod(Qt * sqrt(w))
        drop(St[b, ] %*% solve(Mb, St[b, ]))
      }, numeric(1))
      out$p_Wald_boot <- mean(W_s >= W)
    }
  }
  out
}

# ------------------------------------------------- sequential tests (Sec. 5) --
seq_design_ref <- function(y, spec = c("SEQ1", "SEQ2")) {
  spec <- match.arg(spec)
  if (spec == "SEQ1") {
    Y <- y[-1]; u1 <- ranks01(y[-length(y)])
    return(list(Y = Y, Z = sapply(1:8, function(j) leg01(u1, j)), blocks = rep(1L, 8), lag = 1L))
  }
  T <- length(y)
  Y <- y[3:T]; u1 <- ranks01(y[2:(T - 1)]); u2 <- ranks01(y[1:(T - 2)])
  cols <- list(); blocks <- integer(0)
  for (deg in 1:4) {
    for (i in deg:0) cols[[length(cols) + 1]] <- leg01(u1, i) * leg01(u2, deg - i)
    blocks <- c(blocks, deg + 1L)
  }
  list(Y = Y, Z = do.call(cbind, cols), blocks = blocks, lag = 2L)
}

seq_core <- function(Y, Z, blocks, V = NULL) {
  e <- Y - mean(Y)
  Zc <- sweep(Z, 2, colMeans(Z))
  A <- Zc * e
  L <- t(chol(crossprod(A)))                           # lower triangular, A'A = L L'
  D <- cumsum(blocks)
  eta <- forwardsolve(L, drop(crossprod(Zc, e)))
  lm <- cumsum(eta^2)[D]
  an_v <- (lm - D) / sqrt(2 * D)
  out <- list(N = length(Y), K = D[length(D)], AN = max(an_v), OS = max(lm / D),
              LMall = lm[length(lm)], k_AN = which.max(an_v), LM_profile = lm)
  if (!is.null(V)) {
    Sb <- crossprod(Zc, t(V * rep(e, each = nrow(V))))  # K x B
    etab <- forwardsolve(L, Sb)
    lmb <- apply(etab^2, 2, cumsum)[D, , drop = FALSE]  # length(D) x B
    anb <- apply((lmb - D) / sqrt(2 * D), 2, max)
    osb <- apply(lmb / D, 2, max)
    out$p_AN_boot <- mean(anb >= out$AN)
    out$p_OS_boot <- mean(osb >= out$OS)
    out$p_LMall_boot <- mean(lmb[nrow(lmb), ] >= out$LMall)
    out$mean_AN_boot <- mean(anb)
  }
  out
}

# Asymptotic null law of AN and OS: partial sums of independent chi-square
# increments with the block sizes as degrees of freedom (Theorem 5), by simulation.
seq_null_law <- function(blocks, nsim = 2e5) {
  D <- cumsum(blocks)
  zz <- matrix(rnorm(nsim * D[length(D)]), nsim)
  lm <- t(apply(zz^2, 1, cumsum))[, D, drop = FALSE]
  list(AN = sort(apply(sweep(sweep(lm, 2, D), 2, sqrt(2 * D), "/"), 1, max)),
       OS = sort(apply(sweep(lm, 2, D, "/"), 1, max)))
}

# ------------------------------------------- Escanciano and Mayoral (2010) ---
em_core <- function(y, m0 = 3, d = NULL, q = 2.4, center = FALSE, form = c("eq18", "eq4")) {
  form <- match.arg(form)
  if (center) y <- y - mean(y)
  Y <- y[-1]; X <- y[-length(y)]; n <- length(Y)
  if (is.null(d)) d <- if (n < 150) 5 else if (n < 250) 8 else 11
  s2 <- mean(Y^2)
  o <- order(X, method = "radix")                      # stable
  Ys <- Y[o]
  R <- cumsum(Ys) / sqrt(s2 * n)
  tau2 <- cumsum(Ys^2) / (s2 * n)
  w <- (seq_len(d) - 0.5) * pi
  eps <- if (form == "eq4") {
    w * sqrt(2) / (s2 * n) * drop((Ys^2 * R) %*% sin(outer(tau2, w)))
  } else {
    sqrt(2) / sqrt(s2 * n) * drop(Ys %*% cos(outer(tau2, w)))
  }
  Tm <- cumsum(eps^2)
  m <- seq_len(d)
  pen <- if (max(abs(eps)) > sqrt(q * log(n))) 2 * m else 2 * m * log(n)
  L <- ifelse(m >= m0, Tm - pen, -Inf)
  mt <- which.max(L)
  list(d = d, m = mt, T_dd = Tm[mt], p_dd = pchisq(Tm[mt], m0, lower.tail = FALSE),
       T_m0 = Tm[m0], p_m0 = pchisq(Tm[m0], m0, lower.tail = FALSE), eps = eps)
}

# ----------------------------------------- Escanciano and Lobato (2009) AQ ---
aq_core <- function(y, max_lag = 10, q = 2.4) {
  T <- length(y); d <- y - mean(y); d2 <- d^2
  gam <- vapply(1:max_lag, function(j) sum(d[(j + 1):T] * d[1:(T - j)]) / T, 0)
  tau <- vapply(1:max_lag, function(j) sum(d2[(j + 1):T] * d2[1:(T - j)]) / (T - j), 0)
  ac3 <- gam^2 / tau
  BP <- T * cumsum(ac3)
  pin <- if (sqrt(T) * sqrt(max(ac3)) <= sqrt(q * log(T))) log(T) else 2
  p_sel <- which.max(BP - (1:max_lag) * pin)
  list(stat = BP[p_sel], p = pchisq(BP[p_sel], 1, lower.tail = FALSE), lag = p_sel)
}

# ------------------------------- Choi (1999) automatic VR, Kim (2009) bootstrap ---
qs_kernel <- function(x) {
  a <- 6 * pi * x / 5
  25 / (12 * pi^2 * x^2) * (sin(a) / a - cos(a))
}

# Statistic for each column of Ymat (columns are series, already demeaned if wanted)
avr_stat_cols <- function(Ymat) {
  Ymat <- as.matrix(Ymat); T <- nrow(Ymat)
  y0 <- Ymat[1:(T - 2), , drop = FALSE]; y1 <- Ymat[2:(T - 1), , drop = FALSE]
  alpha <- colSums(y0 * y1) / colSums(y0^2)          # as vrtest::AR1 (drops last obs)
  lq <- 1.3221 * ((4 * alpha^2 / (1 - alpha)^4) * T)^0.2
  L <- 2^ceiling(log2(2 * T))
  Fz <- mvfft(rbind(Ymat, matrix(0, L - T, ncol(Ymat))))
  acov <- Re(mvfft(Fz * Conj(Fz), inverse = TRUE))[1:T, , drop = FALSE] / L
  rho <- sweep(acov[-1, , drop = FALSE], 2, acov[1, ], "/")
  i <- 1:(T - 1)
  k <- qs_kernel(outer(i, lq, "/"))
  vrsum <- 1 + 2 * colSums(k * rho)
  list(stat = sqrt(T / lq) * (vrsum - 1) / sqrt(2), vrsum = vrsum, lq = lq)
}

avr_core <- function(y, W = NULL) {
  yd <- y - mean(y)
  s <- avr_stat_cols(yd)
  out <- list(stat = s$stat, vrsum = s$vrsum)
  if (!is.null(W)) {
    sb <- avr_stat_cols(t(W) * yd)$stat
    out$p_boot <- mean(abs(sb) > abs(s$stat))
    out$mean_abs_boot <- mean(abs(sb))
  }
  out
}

# ----------------------------------------- Dominguez and Lobato (2003) DL ----
dl_dominance <- function(ym, p) {
  n <- length(ym)
  Z <- sapply(1:p, function(k) ym[(p - k + 1):(n - k)])
  Z <- matrix(Z, ncol = p)
  A <- matrix(TRUE, n - p, n - p)
  for (k in 1:p) A <- A & outer(Z[, k], Z[, k], ">=")  # A[j, i] = 1(Z_i <= Z_j)
  A * 1
}

dl_core <- function(y, p = 1, W = NULL) {
  ym <- y - mean(y); n <- length(ym)
  e <- ym[(p + 1):n]
  A <- dl_dominance(ym, p)
  c0 <- drop(A %*% e)
  s2 <- sum(ym^2) / (n - p)
  out <- list(Cp = sum(c0^2) / (s2 * (n - p)^2),
              Kp = max(abs(c0)) / sqrt(n - p) / sqrt(s2))
  if (!is.null(W)) {
    Wc <- W - rowMeans(W)
    Ys <- Wc * rep(ym, each = nrow(W))
    Ys <- Ys - rowMeans(Ys)
    Es <- Ys[, (p + 1):n, drop = FALSE]
    cs <- Es %*% t(A)                                   # indicators held fixed
    s2s <- rowSums(Ys^2) / (n - p)
    Cps <- rowSums(cs^2) / (s2s * (n - p)^2)
    Kps <- apply(abs(cs), 1, max) / sqrt(n - p) / sqrt(s2s)
    out$p_Cp_boot <- mean(Cps > out$Cp); out$p_Kp_boot <- mean(Kps > out$Kp)
    out$mean_Cp_boot <- mean(Cps); out$mean_Kp_boot <- mean(Kps)
  }
  out
}

# ------------------------------------- Escanciano and Velasco (2006) GS ------
# D_n^2 = sum_{j=1}^{n-1} (j pi)^-2 (n-j+1)^-1 e[j+1:n]' K e[j+1:n] / var(e), with the
# Gaussian kernel K[s,t] = exp(-(y_s - y_t)^2 / 2) of the raw lagged values. Computed by a
# trapezoid Fourier representation of the kernel and FFT cross-correlations (O(M n log n)).
gs_nodes <- function(y1, tol_arg = 6.5) {
  D <- max(y1) - min(y1)
  h <- 2 * pi / (D + tol_arg)
  M <- ceiling(tol_arg / h)
  x <- h * (0:M)
  w <- 2 * h * dnorm(x); w[1] <- h * dnorm(0)
  list(x = x, w = w)
}

gs_quadforms <- function(Emat, y1) {
  # Emat: n x m matrix (columns are series e); returns the m quadratic forms
  Emat <- as.matrix(Emat); n <- nrow(Emat)
  nd <- gs_nodes(y1)
  L <- 2^ceiling(log2(2 * n - 1))
  FE <- mvfft(rbind(Emat, matrix(0, L - n, ncol(Emat))))
  j <- 1:(n - 1)
  a <- 1 / ((j * pi)^2 * (n - j + 1))
  out <- numeric(ncol(Emat))
  for (m in seq_along(nd$x)) {
    for (f in c("cos", "sin")) {
      if (f == "sin" && nd$x[m] == 0) next
      g <- if (f == "cos") cos(nd$x[m] * y1) else sin(nd$x[m] * y1)
      Fg <- Conj(fft(c(g, rep(0, L - length(g)))))
      R <- Re(mvfft(FE * Fg, inverse = TRUE))[2:n, , drop = FALSE] / L
      out <- out + nd$w[m] * colSums(a * R^2)
    }
  }
  out
}

gs_core <- function(y, W = NULL) {
  n <- length(y); e <- y - mean(y); y1 <- y[1:(n - 1)]
  if (is.null(W)) {
    q <- gs_quadforms(matrix(e), y1)
    return(list(stat = q / var(e)))
  }
  Eb <- W * rep(e, each = nrow(W)); Eb <- Eb - rowMeans(Eb)
  q <- gs_quadforms(cbind(e, t(Eb)), y1)
  list(stat = q[1] / var(e), p_boot = mean(q[-1] > q[1]))
}

gs_stat_direct <- function(y) {                       # O(n^3); for validation only
  n <- length(y); e <- y - mean(y); v <- var(e); y1 <- y[1:(n - 1)]
  K <- exp(-0.5 * outer(y1, y1, "-")^2)
  tot <- 0
  for (j in 1:(n - 1)) {
    ej <- e[(j + 1):n]
    tot <- tot + drop(ej %*% K[1:(n - j), 1:(n - j)] %*% ej) / ((j * pi)^2 * (n - j + 1))
  }
  tot / v
}
