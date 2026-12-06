# Deterministic bootstrap weights shared with the Python reference (see lcg_weights.py).
# state_{i+1} = (69069 * state_i + 1) mod 2^32, u_i = (state_i + 0.5) / 2^32; exact in double arithmetic.
lcg_uniform <- function(n, seed) {
  out <- numeric(n)
  s <- seed %% 4294967296
  for (i in seq_len(n)) {
    s <- (69069 * s + 1) %% 4294967296
    out[i] <- (s + 0.5) / 4294967296
  }
  out
}

lcg_weights <- function(B, T, kind = c("rademacher", "mammen", "normal"), seed = 1) {
  kind <- match.arg(kind)
  n <- B * T
  if (kind == "normal") {
    m <- n + (n %% 2)
    u <- lcg_uniform(m, seed)
    u1 <- u[c(TRUE, FALSE)]; u2 <- u[c(FALSE, TRUE)]
    r <- sqrt(-2 * log(u1))
    z <- numeric(m)
    z[c(TRUE, FALSE)] <- r * cos(2 * pi * u2)
    z[c(FALSE, TRUE)] <- r * sin(2 * pi * u2)
    return(matrix(z[seq_len(n)], nrow = B, ncol = T, byrow = TRUE))
  }
  u <- matrix(lcg_uniform(n, seed), nrow = B, ncol = T, byrow = TRUE)
  if (kind == "rademacher") return(ifelse(u < 0.5, -1, 1))
  s5 <- sqrt(5)
  p <- (s5 + 1) / (2 * s5)
  ifelse(u > p, (s5 + 1) / 2, -(s5 - 1) / 2)
}
