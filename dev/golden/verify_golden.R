# Check the R reference implementation (dev/reference/R/ref_impl.R) against the golden
# values computed with the Python reference (golden_values.csv).
# Run from dev/golden:  Rscript verify_golden.R
source("lcg_weights.R")
source(file.path("..", "reference", "R", "ref_impl.R"))
G <- read.csv("golden_values.csv", stringsAsFactors = FALSE)
B <- 99
SEED <- c(rademacher = 1001, mammen = 2002, normal = 3003)
DIRECTIONS <- matrix(c(pi / 10, -sqrt(1.5), cos(pi / 5), sqrt(5) / 2, sqrt(2) - 1, -1 / sqrt(2)),
                     nrow = 2, byrow = TRUE)
ser <- function(name) scan(sprintf("series_%s.csv", name), quiet = TRUE)
parse_cfg <- function(s) {
  kv <- strsplit(strsplit(s, ";")[[1]], "=")
  setNames(lapply(kv, function(x) if (length(x) > 1) x[2] else NA), sapply(kv, `[`, 1))
}
res <- list()
for (cs in unique(G$case)) {
  g <- G[G$case == cs, ]
  name <- g$series[1]; test <- g$test[1]; cfg <- parse_cfg(g$config[1])
  y <- ser(name); T <- length(y)
  got <- switch(test,
    mdh_reg = {
      lags <- if (cfg$lags == "default") default_lags(T) else as.integer(strsplit(cfg$lags, ":")[[1]])
      lm <- lag_matrix(y, lags)
      X <- mdh_design_matrix(lm$Z, cfg$design, as.integer(cfg$k),
                             directions = if (cfg$design == "projection") DIRECTIONS else NULL)
      V <- lcg_weights(B, T, "rademacher", SEED["rademacher"])[, (lm$M + 1):T, drop = FALSE]
      reg_core(lm$y, X, cfg$null, V)
    },
    mdh_seq = {
      sd <- seq_design_ref(y, cfg$spec)
      V <- lcg_weights(B, T, "rademacher", SEED["rademacher"])[, (sd$lag + 1):T, drop = FALSE]
      r <- seq_core(sd$Y, sd$Z, sd$blocks, V)
      for (j in seq_along(r$LM_profile)) r[[paste0("LM_step", j)]] <- r$LM_profile[j]
      r
    },
    mdh_em = {
      r <- em_core(y, center = as.logical(cfg$center), form = cfg$form)
      for (j in seq_along(r$eps)) r[[paste0("eps", j)]] <- r$eps[j]
      r
    },
    mdh_aq = aq_core(y),
    mdh_avr = avr_core(y, lcg_weights(B, T, "normal", SEED["normal"])),
    mdh_dl = dl_core(y, as.integer(cfg$p), lcg_weights(B, T, "mammen", SEED["mammen"])),
    mdh_gs = {
      r <- gs_core(y, lcg_weights(B, T, "mammen", SEED["mammen"]))
      if (T <= 300) r$stat_direct <- gs_stat_direct(y)
      r
    })
  for (i in seq_len(nrow(g))) {
    q <- g$quantity[i]
    if (q %in% c("p_AN_asy", "p_OS_asy")) next          # simulated null law: checked separately
    v <- got[[q]]
    if (is.null(v)) { res[[length(res) + 1]] <- data.frame(case = cs, quantity = q, ref = g$value[i], r = NA, err = Inf); next }
    err <- abs(v - g$value[i]) / max(1, abs(g$value[i]))
    res[[length(res) + 1]] <- data.frame(case = cs, quantity = q, ref = g$value[i], r = v, err = err)
  }
}
res <- do.call(rbind, res)
bad <- res[!is.finite(res$err) | res$err > 1e-8, ]
cat(sprintf("%d quantities checked, %d mismatches (relative tolerance 1e-8)\n", nrow(res), nrow(bad)))
if (nrow(bad)) print(head(bad[order(-bad$err), ], 40))
# asymptotic p-values of the sequential tests: simulated null law, tolerance 0.005
set.seed(1)
law <- list(SEQ1 = seq_null_law(rep(1L, 8)), SEQ2 = seq_null_law(2:5))
for (cs in unique(G$case[G$test == "mdh_seq"])) {
  g <- G[G$case == cs, ]; spec <- parse_cfg(g$config[1])$spec
  an <- g$value[g$quantity == "AN"]; os <- g$value[g$quantity == "OS"]
  pa <- mean(law[[spec]]$AN >= an); po <- mean(law[[spec]]$OS >= os)
  cat(sprintf("%-22s p_AN_asy ref %.4f R %.4f | p_OS_asy ref %.4f R %.4f\n", cs,
              g$value[g$quantity == "p_AN_asy"], pa, g$value[g$quantity == "p_OS_asy"], po))
}
