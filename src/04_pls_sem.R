# Step 4 - O3 PLS-SEM with seminr (pre-specified estimator; analysis_plan.md, O3: H3a-H3d)
#
# Status: written to the frozen specification but NOT YET EXECUTED - R was not installed on the analysis
# machine when the pipeline was built. Results in outputs/results/*_O3_* currently come from 04b_pls_sem_python.py
# (recorded deviation). Run this script once R is available and report its output as the primary O3 result.
#
# Requirements: install.packages(c("seminr", "jsonlite"))
# Usage:        GAMF_DATA_MODE=SYNTHETIC Rscript src/04_pls_sem.R   (from the repository root)
#
# Specification (identical to the Python fallback):
#   Stage 1  D1-D5, D7 (Mode A) -> DELIV, PERF; D6 -> DELIV; DELIV -> PERF  -> lower-order construct scores
#   Stage 2  MAT measured by the stage-1 scores of D1-D5, D7 (disjoint two-stage higher-order construct)
#            MAT -> DELIV, D6 -> DELIV, MAT -> PERF, DELIV -> PERF, MAT x D6 -> DELIV (two-stage interaction)
#   Bootstrap 5,000 resamples, seed 42, percentile 95% CI.

suppressPackageStartupMessages({
  library(seminr)
  library(jsonlite)
})

set.seed(42)
label <- toupper(Sys.getenv("GAMF_DATA_MODE", "SYNTHETIC"))
root <- normalizePath(".")
firm <- read.csv(file.path(root, "data", "processed", paste0(label, "_firm_items.csv")))
firm <- firm[complete.cases(firm[, grepl("^Q", names(firm))]), ]
n_firms <- nrow(firm)
results_dir <- file.path(root, "outputs", "results")
dir.create(results_dir, showWarnings = FALSE)

q <- function(from, to) sprintf("Q%02d", from:to)
items <- list(D1 = q(7, 10), D2 = q(11, 14), D3 = q(15, 18), D4 = q(19, 22), D5 = q(23, 27),
              D6 = q(28, 32), D7 = q(33, 36), DELIV = q(37, 42), PERF = q(43, 48))
locs <- c("D1", "D2", "D3", "D4", "D5", "D7")

# ---- Stage 1: lower-order construct scores ------------------------------------------------------------
mm1 <- do.call(constructs, lapply(names(items), function(k) composite(k, items[[k]], weights = mode_A)))
sm1 <- relationships(
  paths(from = locs, to = c("DELIV", "PERF")),
  paths(from = "D6", to = "DELIV"),
  paths(from = "DELIV", to = "PERF")
)
stage1 <- estimate_pls(data = firm, measurement_model = mm1, structural_model = sm1)
s1 <- as.data.frame(stage1$construct_scores)
stage2_data <- cbind(firm, setNames(s1[, locs], paste0("S_", locs)))

# ---- Stage 2 + two-stage interaction ------------------------------------------------------------------
mm2 <- constructs(
  composite("MAT", paste0("S_", locs), weights = mode_A),
  composite("D6", items$D6, weights = mode_A),
  composite("DELIV", items$DELIV, weights = mode_A),
  composite("PERF", items$PERF, weights = mode_A),
  interaction_term(iv = "MAT", moderator = "D6", method = two_stage)
)
sm2 <- relationships(
  paths(from = c("MAT", "D6", "MAT*D6"), to = "DELIV"),
  paths(from = c("MAT", "DELIV"), to = "PERF")
)
model <- estimate_pls(data = stage2_data, measurement_model = mm2, structural_model = sm2)
boot <- bootstrap_model(seminr_model = model, nboot = 5000, cores = 1, seed = 42)

sm <- summary(model)
sb <- summary(boot, alpha = 0.05)
paths_tbl <- as.data.frame(sb$bootstrapped_paths)
paths_tbl$path <- rownames(paths_tbl)
indirect <- specific_effect_significance(boot, from = "MAT", through = "DELIV", to = "PERF", alpha = 0.05)

# Note: the stage-1 scores are treated as fixed in the stage-2 bootstrap (standard two-stage practice).
pred <- predict_pls(model = model, technique = predict_DA, noFolds = 10, reps = 10)
pred_sum <- summary(pred)

# Saturated-model SRMR (same definition as the Python fallback): implied r_ij = l_i l_j r(LV_a, LV_b)
srmr_saturated <- function(m, data) {
  lo <- m$outer_loadings
  keep <- colnames(lo)[!grepl("\\*", colnames(lo))]
  inds <- unlist(lapply(keep, function(lv) rownames(lo)[lo[, lv] != 0]))
  owner <- unlist(lapply(keep, function(lv) rep(lv, sum(lo[, lv] != 0))))
  lam <- unlist(lapply(keep, function(lv) lo[lo[, lv] != 0, lv]))
  R <- cor(data[, inds])
  lvR <- cor(m$construct_scores[, keep])
  implied <- outer(seq_along(inds), seq_along(inds), Vectorize(function(i, j)
    lam[i] * lam[j] * ifelse(owner[i] == owner[j], 1, lvR[owner[i], owner[j]])))
  lt <- lower.tri(R)
  sqrt(mean((R[lt] - implied[lt])^2))
}
srmr <- srmr_saturated(model, stage2_data)

out_prefix <- file.path(results_dir, paste0(label, "_O3_seminr_"))
write.csv(cbind(data_label = label, estimator = "seminr", n_firms = n_firms, paths_tbl), paste0(out_prefix, "paths.csv"), row.names = FALSE)
write.csv(cbind(data_label = label, as.data.frame(sm$fSquare)), paste0(out_prefix, "f2.csv"))
write.csv(cbind(data_label = label, as.data.frame(sm$paths)), paste0(out_prefix, "r2_paths.csv"))
writeLines(toJSON(list(
  data_label = label, estimator = "seminr", n_firms = n_firms, seed = 42, nboot = 5000,
  indirect_MAT_DELIV_PERF = as.list(indirect),
  srmr_saturated = srmr,
  q2_predict = capture.output(print(pred_sum))
), auto_unbox = TRUE, pretty = TRUE), paste0(out_prefix, "summary.json"))
cat("seminr O3 results written with prefix", out_prefix, "\n")
