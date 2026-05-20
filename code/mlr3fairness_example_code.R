library(mlr3verse)
library(mlr3fairness)

task = tsk("compas")
task$col_roles$pta = "sex"
measure = msr("classif.ce")
learner = lrn("classif.rpart", predict_type = "prob")
# learner$param_set$values$cost = to_tune(p_dbl(1e-5, 1e5, logscale = TRUE))
# learner$param_set$values$gamma = to_tune(p_dbl(1e-5, 1e5, logscale = TRUE))
# learner$param_set$values$kernel = to_tune(c("polynomial", "radial"))
# learner$param_set$values$degree = to_tune(1, 4)

learner$param_set$values$maxdepth = to_tune(1, 10)
learner$param_set$values$minsplit = to_tune(15, 25)

resampling_inner = rsmp("cv", folds = 3)
terminator = trm("none")
tuner = tnr("grid_search", resolution = 3)

at = AutoTuner$new(
  learner = learner,
  resampling = resampling_inner,
  measure = measure,
  terminator = terminator,
  tuner = tuner,
  store_models = TRUE)

resampling_outer = rsmp("cv", folds = 3)
rr = resample(task = task, learner = at, resampling = resampling_outer, store_models = TRUE)
rr
extract_inner_tuning_results(rr)
rr$score()
rr$aggregate()

rr$score(msrs(list("fairness.acc", "fairness.tpr")))
rr$aggregate(msrs(list("fairness.acc", "fairness.tpr")))
x <- -rr$score(meas)[,"subgroup.tpr_Male"]+rr$score(meas)[,"subgroup.tpr_Female"]
mean(x$subgroup.tpr_Male)
# => Yes, that's the same as fairness.tpr
 
my_msrs <- msrs(list("fairness.acc", "fairness.cv", "fairness.eod", "fairness.fnr",
  "fairness.fpr", "fairness.npv", "fairness.pp", "fairness.ppv", "fairness.tnr",
  "fairness.tpr"))
rr$aggregate(my_msrs)

meas=groupwise_metrics(msr("classif.tpr"), task)
meas2=groupwise_metrics(msr("classif.acc"), task)
rr$score(meas)

at$train(task)
at$tuning_instance$result

predictions = at$predict(task)
fairness_prediction_density(predictions, task)
fairness_tensor(predictions, task = task, normalize = "none")

# Benchmark
design = benchmark_grid(
  tasks = task,
  learners = lrns(c("classif.ranger", "classif.rpart"),
                predict_type = "prob"),
  resamplings = rsmps("cv", folds = 3)
)

bmr = benchmark(design)
fairness_prediction_density(bmr)

fairness_accuracy_tradeoff(bmr, msr("fairness.fpr"))

# Compare metrics
compare_metrics(predictions, msrs(c("fairness.fpr", "fairness.tpr")), task)
compare_metrics(bmr, msrs(c("classif.ce", "fairness.fpr", "fairness.tpr")))
compare_metrics(rr, msrs(c("classif.ce", "fairness.fpr", "fairness.tpr")))
compare_metrics(rr, meas)
compare_metrics(rr, my_msrs)
