# =============================================================================
# Friedman + Nemenyi post-hoc analysis with CD diagrams
# Metrics: accuracy, f1, precision, recall, roc_auc, dp, eopp, eodds
# Workflows: No Intervention, Variable Blinding, Reweighing, Sampling
# Tasks: 18 log variants (9 hiring + 9 lending)
# =============================================================================

# --- 0. Install and load required packages -----------------------------------

if (!requireNamespace("scmamp", quietly = TRUE)) {
  install.packages("scmamp")
}
if (!requireNamespace("ggplot2", quietly = TRUE)) {
  install.packages("ggplot2")
}

library(scmamp)
library(ggplot2)

# --- 1. Configuration --------------------------------------------------------

# Set this to the folder containing the eight CSV files
data_dir <- "C:/Users/tbjac/Documents/uni/masterarbeit/results/prediction"

# Set this to the folder where CD diagram PDFs will be saved
output_dir <- "C:/Users/tbjac/Documents/uni/masterarbeit/results/cd_diagrams"

dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# Significance level for Friedman test and Nemenyi test
alpha <- 0.05

# Metrics and their file names.
# higher_is_better = TRUE  -> lower average rank = better (scmamp default)
# higher_is_better = FALSE -> values are negated before ranking so that
#                             lower absolute values rank first
metrics <- list(
  list(name = "Accuracy",                 file = "accuracy.csv",  higher_is_better = TRUE),
  list(name = "F1 Score",                 file = "f1.csv",        higher_is_better = TRUE),
  list(name = "Precision",                file = "precision.csv", higher_is_better = TRUE),
  list(name = "Recall",                   file = "recall.csv",    higher_is_better = TRUE),
  list(name = "ROC AUC",                  file = "roc_auc.csv",   higher_is_better = TRUE),
  list(name = "Demographic Parity Diff.", file = "dp.csv",        higher_is_better = FALSE),
  list(name = "Equal Opportunity Diff.",  file = "eopp.csv",      higher_is_better = FALSE),
  list(name = "Equalized Odds Diff.",     file = "eodds.csv",     higher_is_better = FALSE)
)

# --- 2. Helper: load one CSV and return a numeric matrix --------------------
#   Rows = tasks, columns = workflows.
#   The first column of the CSV is the task label (row names).

load_metric <- function(filepath) {
  df <- read.csv(filepath, row.names = 1, check.names = FALSE)
  as.matrix(df)
}

# --- 3. Helper: safe length-aware check for a scalar numeric value ----------

is_valid_scalar <- function(x) {
  length(x) == 1 && !is.na(x)
}

# --- 4. Helper: compute Nemenyi critical difference from closed-form formula -
#   The Nemenyi CD is:  q_alpha * sqrt(k * (k + 1) / (6 * N))
#   where q_alpha is the critical value from the Studentized range distribution
#   divided by sqrt(2), tabulated for k comparisons at significance level alpha.
#   Source: Demsar (2006), Table 5.
#
#   Tabulated q_alpha values (alpha = 0.05) for k = 2..10:
#   k:  2      3      4      5      6      7      8      9      10
#   q:  1.960  2.344  2.569  2.728  2.850  2.949  3.031  3.102  3.164

nemenyi_cd <- function(k, N, alpha = 0.05) {
  # q_alpha table for alpha = 0.05, k = 2..10
  q_table_005 <- c(1.960, 2.344, 2.569, 2.728, 2.850, 2.949, 3.031, 3.102, 3.164)
  # q_alpha table for alpha = 0.10, k = 2..10
  q_table_010 <- c(1.645, 2.052, 2.291, 2.459, 2.589, 2.693, 2.780, 2.855, 2.920)

  if (abs(alpha - 0.05) < 1e-9) {
    q_table <- q_table_005
  } else if (abs(alpha - 0.10) < 1e-9) {
    q_table <- q_table_010
  } else {
    stop("nemenyi_cd: only alpha = 0.05 or alpha = 0.10 are supported by the lookup table.")
  }

  if (k < 2 || k > 10) {
    warning("nemenyi_cd: k is outside the tabulated range [2, 10]; returning NA.")
    return(NA_real_)
  }

  q_alpha <- q_table[k - 1]
  q_alpha * sqrt(k * (k + 1) / (6 * N))
}

# --- 5. Core analysis function ----------------------------------------------
#   mat            : numeric matrix (tasks x workflows), NAs allowed
#   metric_name    : string used in titles and file names
#   higher_better  : logical -- if FALSE the matrix is negated before analysis
#   alpha          : significance level

analyze_metric <- function(mat, metric_name, higher_better, alpha, output_dir) {

  cat("\n", strrep("=", 70), "\n", sep = "")
  cat("Metric:", metric_name, "\n")

  # ---- 5a. Handle NAs -------------------------------------------------------
  # Rows that contain any NA cannot be included in a complete-block design.
  # We drop them and report which tasks were excluded.
  complete_rows <- complete.cases(mat)
  if (any(!complete_rows)) {
    excluded <- rownames(mat)[!complete_rows]
    cat("  NOTE: The following tasks are excluded due to missing values:\n")
    cat("        ", paste(excluded, collapse = ", "), "\n")
  }
  mat_complete <- mat[complete_rows, , drop = FALSE]

  n_tasks     <- nrow(mat_complete)
  n_workflows <- ncol(mat_complete)

  cat("  Tasks used:", n_tasks, "  Workflows:", n_workflows, "\n")

  if (n_tasks < 3) {
    cat("  SKIP: fewer than 3 complete tasks -- Friedman test not applicable.\n")
    return(invisible(NULL))
  }

  # ---- 5b. Negate if lower-is-better ----------------------------------------
  mat_ranked <- if (!higher_better) -mat_complete else mat_complete

  # ---- 5c. Friedman test ----------------------------------------------------
  friedman_result <- friedmanTest(mat_ranked)
  p_friedman      <- friedman_result$p.value

  cat(sprintf("  Friedman test: chi2 = %.4f, df = %d, p = %.4f %s\n",
              friedman_result$statistic,
              friedman_result$parameter,
              p_friedman,
              ifelse(p_friedman < alpha, "*** SIGNIFICANT ***", "(not significant)")))

  # ---- 5d. Average ranks (always computed and printed) ----------------------
  avg_ranks <- colMeans(rankMatrix(mat_ranked))
  cat("  Average ranks:\n")
  for (wf in names(avg_ranks)) {
    cat(sprintf("    %-30s %.3f\n", wf, avg_ranks[wf]))
  }

  # ---- 5e. Nemenyi post-hoc test (only if Friedman is significant) ----------
  cd_value <- NULL
  diff_mat <- NULL

  if (p_friedman >= alpha) {
    cat("  Skipping post-hoc test: Friedman result is not significant.\n")
  } else {
    # Compute CD from closed-form Demsar (2006) formula -- avoids relying on
    # scmamp's nemenyiTest returning a valid critical.difference field,
    # which is inconsistent across scmamp versions.
    cd_value <- nemenyi_cd(k = n_workflows, N = n_tasks, alpha = alpha)

    if (is_valid_scalar(cd_value)) {
      cat(sprintf("  Critical difference (CD) = %.4f  (alpha = %.2f)\n",
                  cd_value, alpha))
    } else {
      cat("  Critical difference (CD) = could not be computed\n")
      cd_value <- NULL
    }

    # Pairwise rank differences from nemenyiTest diff matrix
    nem      <- nemenyiTest(mat_ranked, alpha = alpha)
    diff_mat <- nem$diff.matrix

    cat("  Pairwise rank differences (|diff| > CD => significant):\n")
    wf_names <- colnames(diff_mat)
    for (i in seq_len(nrow(diff_mat) - 1)) {
      for (j in (i + 1):ncol(diff_mat)) {
        d <- diff_mat[i, j]
        if (!is_valid_scalar(d)) {
          cat(sprintf("    %-25s vs %-25s  |diff| = NA (insufficient overlap)\n",
                      wf_names[i], wf_names[j]))
        } else {
          sig <- if (!is.null(cd_value) && abs(d) > cd_value) " ***" else ""
          cat(sprintf("    %-25s vs %-25s  |diff| = %.3f%s\n",
                      wf_names[i], wf_names[j], abs(d), sig))
        }
      }
    }
  }

  # ---- 5f. CD diagram -------------------------------------------------------
  safe_name <- gsub("[^A-Za-z0-9_]", "_", metric_name)
  pdf_path  <- file.path(output_dir, paste0("CD_", safe_name, ".pdf"))

  # plotCD draws the diagram and internally computes its own CD bar.
  # We also annotate the subtitle with our closed-form CD value.
  pdf(pdf_path, width = 8, height = 4)
  plotCD(
    results.matrix = mat_ranked,
    alpha          = alpha,
    cex            = 1.1
  )
  cd_label <- if (!is.null(cd_value)) sprintf("%.3f", cd_value) else "N/A"
  title(
    sub      = sprintf(
      "Friedman p = %.4f  |  CD = %s  |  alpha = %.2f  |  tasks = %d",
      p_friedman, cd_label, alpha, n_tasks
    ),
    cex.main = 1.0,
    cex.sub  = 0.75
  )
  dev.off()

  cat("  CD diagram saved to:", pdf_path, "\n")

  # Return summary list invisibly for optional downstream use
  invisible(list(
    metric         = metric_name,
    n_tasks        = n_tasks,
    excluded_tasks = rownames(mat)[!complete_rows],
    friedman_p     = p_friedman,
    critical_diff  = cd_value,
    avg_ranks      = avg_ranks,
    diff_matrix    = diff_mat
  ))
}

# --- 6. Main loop: run analysis for every metric ----------------------------

results_summary <- list()

for (m in metrics) {
  filepath <- file.path(data_dir, m$file)

  if (!file.exists(filepath)) {
    cat("\nWARNING: File not found, skipping:", filepath, "\n")
    next
  }

  mat <- load_metric(filepath)

  out <- analyze_metric(
    mat           = mat,
    metric_name   = m$name,
    higher_better = m$higher_is_better,
    alpha         = alpha,
    output_dir    = output_dir
  )

  results_summary[[m$name]] <- out
}

# --- 7. Summary table --------------------------------------------------------

cat("\n", strrep("=", 70), "\n", sep = "")
cat("SUMMARY: Friedman test p-values across all metrics\n")
cat(strrep("-", 70), "\n", sep = "")
cat(sprintf("%-35s %10s %10s %10s\n", "Metric", "p-value", "Sig.", "CD"))
cat(strrep("-", 70), "\n", sep = "")
for (nm in names(results_summary)) {
  r <- results_summary[[nm]]
  if (!is.null(r)) {
    cd_str <- if (!is.null(r$critical_diff) && is_valid_scalar(r$critical_diff))
                sprintf("%.3f", r$critical_diff)
              else
                "N/A"
    cat(sprintf("%-35s %10.4f %10s %10s\n",
                nm,
                r$friedman_p,
                ifelse(r$friedman_p < alpha, "YES ***", "no"),
                cd_str))
  }
}
cat(strrep("=", 70), "\n", sep = "")
cat("CD diagrams saved to:", output_dir, "\n")
