# Called by compare.py in a disposable directory with a fresh R library.
.libPaths(c(normalizePath("lib"), .libPaths()))
suppressPackageStartupMessages(library(DA4BCI))
cat(R.version.string, "DA4BCI", as.character(packageVersion("DA4BCI")), "\n")
stopifnot(startsWith(normalizePath(find.package("DA4BCI")), normalizePath("lib")))
read_matrix <- function(name, n, p) {
  v <- readBin(name, "double", n = n*p, size = 8L, endian = "little")
  stopifnot(length(v) == n*p, all(is.finite(v)))
  matrix(v, nrow = n, byrow = TRUE)
}
emit <- function(key, x) {
  x <- as.matrix(x)
  stopifnot(all(is.finite(x)))
  writeBin(as.double(t(x)), paste0(key, ".bin"), size = 8L, endian = "little")
  cat(key, nrow(x), ncol(x), "\n", file = "shapes", append = TRUE)
}
check_case <- function(path, ns, nt, p) {
  old <- setwd(path)
  on.exit(setwd(old))
  x <- read_matrix("x", ns, p)
  y <- read_matrix("y", nt, p)
  labels <- as.vector(read_matrix("labels", ns, 1))
  emit("x", x)
  emit("y", y)
  emit("labels", labels)
  bw <- sigma_med(x, y)
  emit("sigma", bw)
  emit("geodesic_3", compute_geodesic(x, y, d = 3))
  metrics <- function(key, a, b) {
    s <- distanceSummary(a, b, sigma = bw)
    for (m in names(s)) emit(paste(key, m, sep = "."), s[[m]])
  }
  metrics("input", x, y)
  controls <- list(
    coral = list(), pt = list(), rd = list(), art = list(),
    sa = list(k = 3), gfk = list(dim_subspace = 3),
    tca = list(k = 3, sigma = bw), mida = list(k = 3, sigma = bw, max = FALSE),
    ot = list(eps = bw^2/4, maxit = 5000, tol = 1e-9),
    m3d = list(source_labels = labels, l_iter = 3,
               stage1 = list(method = "tca", control = list(k = 3, sigma = bw)),
               stage2 = list(method = "sa", control = list(k = 3, dim_subspace = 3))),
    lsc = list(source_labels = labels, prior_strength = 5, maxit = 200, tol = 1e-8)
  )
  # CORAL, PT, RD and ART already use their defaults below.
  for (m in c("sa", "tca", "mida", "m3d", "lsc", "gfk", "ot")) {
    ctrl <- if (m %in% c("m3d", "lsc")) list(source_labels = labels) else list()
    z <- domain_adaptation(x, y, m, ctrl)
    emit(paste0("default.", m, ".source"), z$weighted_source_data)
    emit(paste0("default.", m, ".target"), z$target_data)
    if (m == "ot") {
      stopifnot(z$converged, z$residual <= 1e-7)
      emit("default.ot.epsilon", z$epsilon)
      emit("default.ot.residual", z$residual)
    }
  }
  for (m in names(controls)) {
    z <- domain_adaptation(x, y, m, controls[[m]])
    a <- z$weighted_source_data
    b <- z$target_data
    emit(paste0(m, ".source"), a)
    emit(paste0(m, ".target"), b)
    metrics(m, a, b)
    if (m == "coral") {
      shift <- evaluate_shift(x, y, a, b)
      stopifnot(identical(shift$Metric, c("MMD", "Wasserstein")))
      emit("shift", shift[c("Before", "After")])
      emit("gap_before", norm(cov(x) - cov(y), "F"))
      emit("gap_after", norm(cov(a) - cov(b), "F"))
    }
    if (m == "pt") {
      M <- z$transformation_matrix
      cs <- DA4BCI:::LW_covariance(scale(x, scale = FALSE))
      ct <- DA4BCI:::LW_covariance(scale(y, scale = FALSE))
      residual <- norm(t(M) %*% cs %*% M - ct, "F") / norm(ct, "F")
      stopifnot(residual < 1e-10)
      emit("pt.matrix", M)
      emit("pt.residual", residual)
    }
    if (m == "gfk") emit("gfk.kernel", z$G)
    if (m == "lsc") emit("lsc.priors", z$target_priors)
    if (m == "ot") {
      stopifnot(z$converged, z$residual <= 1e-9)
      emit("ot.plan", z$ot_plan)
    }
  }
  # Trials are feature vectors, or regularized covariances of blocks of ten rows.
  recenter <- function(key, trials, state) {
    out <- NULL
    for (trial in trials) {
      step <- recenter_update(state, trial)
      state <- step$state
      out <- rbind(out, as.vector(step$output))
    }
    emit(paste0(key, ".output"), out)
    emit(paste0(key, ".reference"), state$reference)
  }
  recenter("online.features", split(y, row(y)), recenter_init(colMeans(x), weight = 5, rate = 0.05))
  blocks <- lapply(seq_len(nt %/% 10), function(i) crossprod(y[10*i - 9:0, ]) / 10 + diag(p))
  recenter("online.riemann", blocks, recenter_init())
  recenter("online.euclid", blocks, recenter_init(crossprod(x) / ns, weight = 5, metric = "euclid"))
}
cases <- read.csv("cases.csv", stringsAsFactors = FALSE)
for (i in seq_len(nrow(cases))) {
  row <- cases[i, ]
  check_case(row$case, row$ns, row$nt, row$p)
}
