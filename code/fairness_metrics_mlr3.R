library(mlr3verse)
library(mlr3fairness)
library(dplyr)
library(progressr)
library(readr)
library(xtable)
library(tidyr)
progressr::handlers("progress")
future::plan("multisession", workers=2)
set.seed(1051)

#----------------------------------#
#### 0. Settings for Benchmark
#----------------------------------#

# Which use case?
usecase <- "berkeley"
clean_test <- TRUE

# Do benchmark?
benchmark <- !clean_test

# Do evaluation on unseen test data?
eval_orig <- clean_test

if(!((eval_orig & clean_test & !benchmark) | (!eval_orig & !clean_test & benchmark))){
  stop("check settings")
}

# Metric for tuning
measure = msr("classif.ce")

# Number of tuning iterations
n_evals <- 100

# tuner = tnr("grid_search", resolution = 3)
# terminator = trm("none")

tuner = tnr("random_search")
terminator = trm("evals", n_evals = n_evals)

folds <- 3

resampling_inner = rsmp("cv", folds = folds)

resamp <- "subsampling"

if(resamp=="cv"){
  resampling_outer = rsmp("cv", folds = folds)
}else if (resamp=="subsampling"){
  ratio <- 0.8
  repeats <- 100
  resampling_outer = rsmp("subsampling", ratio = ratio, repeats = repeats)
}


# resampling_inner = rsmp("holdout", ratio = 0.8)
# resampling_outer = rsmp("holdout", ratio = 0.8)

if(resamp=="cv"){
  file_out <- paste0(usecase,"_n_evals_", n_evals,"_cv_folds_",folds)
}else if (resamp=="subsampling"){
  file_out <- paste0(usecase,"_n_evals_", n_evals,"_subsamp_ratio_",ratio, "_repeats_",repeats)
}

file_out_test <- paste0(usecase,"_n_evals_", n_evals)

# Metrics for Evaluation
my_msrs <-
  msrs(
    list(
      "classif.acc",
      "classif.auc",
      "classif.tpr",
      "classif.ppv",
      "fairness.acc",
      "fairness.cv",
      "fairness.eod",
      "fairness.fnr",
      "fairness.fpr",
      "fairness.npv",
      "fairness.pp",
      "fairness.ppv",
      "fairness.tnr",
      "fairness.tpr"
    )
  )

my_msrs_short <-
  msrs(
    list(
      "classif.acc",
      "classif.auc",
      #"classif.tpr",
      #"classif.ppv",
      #"fairness.acc",
      "fairness.cv",
      "fairness.eod",
      #"fairness.fnr",
      #"fairness.fpr",
      #"fairness.npv",
      "fairness.pp"
      #"fairness.ppv",
      #"fairness.tnr",
      #"fairness.tpr"
    )
  )

#----------------------------------#
#### 1. Load data sets and define tasks
#----------------------------------#

if (usecase == "berkeley") {
  
  if(clean_test){
    filenames <-
      c(
        "datasets/corrected/berkeley/berkeley_ctgan_fake_only_corrected_80data.csv",
        "datasets/corrected/berkeley/berkeley_ctgan_mixture_corrected_80data.csv",
        "datasets/corrected/berkeley/berkeley_ctgan_mixture_full_corrected_80data.csv",
        "datasets/corrected/berkeley/berkeley_great_fake_only_corrected_80data.csv",
        "datasets/corrected/berkeley/berkeley_great_mixture_corrected_80data.csv",
        "datasets/corrected/berkeley/berkeley_great_mixture_full_corrected_80data.csv",
        "datasets/corrected/berkeley/berkeley_real_only_corrected_80data.csv",
        #"datasets/corrected/berkeley/berkeley_real_only_test_ludwig_corrected_80data.csv",
        "datasets/corrected/berkeley/berkeley_smote_mixture_corrected_80data.csv",
        "datasets/corrected/berkeley/berkeley_smote_mixture_full_corrected_80data.csv"
      )
    
    ids <- sub("_corrected_80data.csv", replacement = "", x = sub(
      "datasets/corrected/berkeley/berkeley_", replacement = "", x = filenames
    )
    )
    
    filename_test <- "datasets/real/berkeley_test.csv"
    id_test <- "test"
    
  }else{
    filenames <-
      c(
        "datasets/corrected/berkeley/berkeley_ctgan_fake_only_corrected.csv",
        "datasets/corrected/berkeley/berkeley_ctgan_mixture_corrected.csv",
        "datasets/corrected/berkeley/berkeley_ctgan_mixture_full_corrected.csv",
        "datasets/corrected/berkeley/berkeley_great_fake_only_corrected.csv",
        "datasets/corrected/berkeley/berkeley_great_mixture_corrected.csv",
        "datasets/corrected/berkeley/berkeley_great_mixture_full_corrected.csv",
        "datasets/corrected/berkeley/berkeley_real_only_corrected.csv",
        "datasets/corrected/berkeley/berkeley_smote_mixture_corrected.csv",
        "datasets/corrected/berkeley/berkeley_smote_mixture_full_corrected.csv"
      )
    
    ids <- sub("_corrected.csv", replacement = "", x = sub(
      "datasets/corrected/berkeley/berkeley_", replacement = "", x = filenames
    )
    )
  }
  
  if(clean_test){
    berkeley <- read_csv(filename_test)
    berkeley$Major <- factor(berkeley$Major)
    berkeley$Gender <- factor(berkeley$Gender)
    berkeley$Admission <- factor(berkeley$Admission)
    
    berkeley_subset = subset(berkeley, select = c("Year", "Major", "Gender", "Admission"))
    task_test = as_task_classif(berkeley_subset, target = "Admission", id = id_test)
    task_test$col_roles$pta = "Gender"
  }
  
  task_list <- vector("list", length = length(filenames))
  for (i in seq_along(filenames)) {
    berkeley <- read_csv(filenames[i])
    berkeley$Major <- factor(berkeley$Major)
    berkeley$Gender <- factor(berkeley$Gender)
    berkeley$Admission <- factor(berkeley$Admission)
    
    berkeley_subset = subset(berkeley, select = c("Year", "Major", "Gender", "Admission"))
    task = as_task_classif(berkeley_subset, target = "Admission", id = ids[i])
    task$col_roles$pta = "Gender"
    task_list[[i]] <- task
  }
}

if (usecase == "adult") {
  filenames <-
    c(
      "datasets/corrected/adult/adult_ctgan_fake_only_corrected.csv",
      "datasets/corrected/adult/adult_ctgan_mixture_corrected.csv",
      "datasets/corrected/adult/adult_ctgan_mixture_full_corrected.csv",
      "datasets/corrected/adult/adult_great_fake_only_corrected.csv",
      "datasets/corrected/adult/adult_great_mixture_corrected.csv",
      "datasets/corrected/adult/adult_great_mixture_full_corrected.csv",
      "datasets/corrected/adult/adult_real_only_corrected.csv",
      "datasets/corrected/adult/adult_smote_mixture_corrected.csv",
      "datasets/corrected/adult/adult_smote_mixture_full_corrected.csv"
    )
  
  ids <- sub("_corrected.csv", replacement = "", x = sub(
    "datasets/corrected/adult/adult_", replacement = "", x = filenames
  )
  )
  
  task_list <- vector("list", length = length(filenames))
  for (i in seq_along(filenames)) {
    adult <- read_csv(filenames[i])
    adult$workclass <- factor(adult$workclass)
    adult$education <- factor(adult$education)
    adult$marital.status <- factor(adult$marital.status)
    adult$occupation <- factor(adult$occupation)
    adult$relationship <- factor(adult$relationship)
    adult$race <- factor(adult$race)
    adult$Gender <- factor(adult$sex)
    adult$native.country <- factor(adult$native.country)
    adult$income <- factor(adult$income)
    
    # TODO: Adult Data: Make proper precocessing such that we do not have to delete so many columns
    # TODO: mlr3: More general, find out how mlr3 can be convinced to cope with new classes at test time
    adult_subset = select(adult, -workclass, -fake, -sex, -education, -native.country, -occupation, -marital.status, -race)
    task = as_task_classif(adult_subset, target = "income", id = ids[i])#$filter(sample(1:nrow(adult), 1000, replace=FALSE))
    task$col_roles$pta = "Gender"
    task_list[[i]] <- task
  }
}

if (usecase == "german") {
  if(clean_test){
    filenames <-
      c(
        "datasets/corrected/german/german_ctgan_fake_only_corrected_80data.csv",
        "datasets/corrected/german/german_ctgan_mixture_corrected_80data.csv",
        "datasets/corrected/german/german_ctgan_mixture_full_corrected_80data.csv",
        "datasets/corrected/german/german_great_fake_only_corrected_80data.csv",
        "datasets/corrected/german/german_great_mixture_corrected_80data.csv",
        "datasets/corrected/german/german_great_mixture_full_corrected_80data.csv",
        "datasets/corrected/german/german_real_only_corrected_80data.csv",
        #"datasets/corrected/german/german_real_only_test_ludwig_corrected_80data.csv",
        "datasets/corrected/german/german_smote_mixture_corrected_80data.csv",
        "datasets/corrected/german/german_smote_mixture_full_corrected_80data.csv"
      )
    
    ids <- sub("_corrected_80data.csv", replacement = "", x = sub(
      "datasets/corrected/german/german_", replacement = "", x = filenames
    )
    )
    
    filename_test <- "datasets/real/german_test.csv"
    id_test <- "test"
    
  }else{
    
    filenames <-
      c(
        "datasets/corrected/german/german_ctgan_fake_only_corrected.csv",
        "datasets/corrected/german/german_ctgan_mixture_corrected.csv",
        "datasets/corrected/german/german_ctgan_mixture_full_corrected.csv",
        "datasets/corrected/german/german_great_fake_only_corrected.csv",
        "datasets/corrected/german/german_great_mixture_corrected.csv",
        "datasets/corrected/german/german_great_mixture_full_corrected.csv",
        "datasets/corrected/german/german_real_only_corrected.csv",
        "datasets/corrected/german/german_smote_mixture_corrected.csv",
        "datasets/corrected/german/german_smote_mixture_full_corrected.csv"
      )
    
    ids <- sub("_corrected.csv", replacement = "", x = sub(
      "datasets/corrected/german/german_", replacement = "", x = filenames
    )
    )
  }
  
  if(clean_test){
    german <- read_csv(filename_test)
    colnames(german) <- make.names(colnames(german))
    
    # Code NAs as extra class
    german$Saving.accounts <- replace(german$Saving.accounts, 
                                      is.na(german$Saving.accounts),
                                      values="unknown")
    
    german$Checking.account <- replace(german$Checking.account, 
                                       is.na(german$Checking.account),
                                       values="unknown")
    
    german$Checking.account <- factor(german$Checking.account)
    german$Housing <- factor(german$Housing)
    german$Purpose <- factor(german$Purpose=="car")
    german$Saving.accounts <- factor(german$Saving.accounts)
    german$Sex <- factor(german$Sex)
    german$Risk <- factor(german$Risk)
    # german_subset = select(german, -Checking.account, -Saving.accounts)
    # german_subset = select(german_subset, -Purpose)
    task_test = as_task_classif(german, target = "Risk", id = id_test)
    task_test$col_roles$pta = "Sex"
  }
  
  task_list <- vector("list", length = length(filenames))
  for (i in seq_along(filenames)) {
    german <- read_csv(filenames[i])
    colnames(german) <- make.names(colnames(german))
    
    # Code NAs as extra class
    german$Saving.accounts <- replace(german$Saving.accounts, 
                                      is.na(german$Saving.accounts),
                                      values="unknown")
    
    german$Checking.account <- replace(german$Checking.account, 
                                       is.na(german$Checking.account),
                                       values="unknown")
    
    german$Checking.account <- factor(german$Checking.account)
    german$Housing <- factor(german$Housing)
    german$Purpose <- factor(german$Purpose=="car")
    german$Saving.accounts <- factor(german$Saving.accounts)
    german$Sex <- factor(german$Sex)
    german$Risk <- factor(german$Risk)
    
    # if(i != 5){
    german_subset = select(german, -fake)
    # }else{
    # german_subset = german
    # }
    #else{
    #   german_subset = select(german, -...1)
    # }
    
    if("Unnamed..0" %in%  colnames(german)){
      german_subset = select(german_subset, -Unnamed..0)
    }
    
    # # QUESTION: German data: Why do we have NAs?
    # # => That's just the case in the original data..
    # # Deleted since we recode those above
    # if(sum(!complete.cases(german_subset))!=0){
    #   german_subset = select(german_subset, -Checking.account, -Saving.accounts)
    # }
    
    # Problem: Small groups => In resampling sometimes new classes on test
    # german_subset = select(german_subset, -Purpose)
    # todo: Better fix for small groups
    # Done: binary car yes/no (this is the largest class)
    
    task = as_task_classif(german_subset, target = "Risk", id = ids[i])#$filter(sample(1:nrow(adult), 1000, replace=FALSE))
    task$col_roles$pta = "Sex"
    task_list[[i]] <- task
    # TODO: Do not add the test task to the task list, keep that separate
    # Test task:
    # if(i==7){
    #   german <- german %>%
    #     filter(Unnamed..0 %in% test_rows)
    #   german_subset = select(german, -fake, -Unnamed..0,-Checking.account, -Saving.accounts, -Purpose)
    #   task_test <- as_task_classif(german_subset, target = "Risk", id = "test_eval")#$filter(sample(1:nrow(adult), 1000, replace=FALSE))
    #   task_test$col_roles$pta = "Sex"
    # }
  }
}

if (usecase == "compas") {
  filenames <-
    c(
      "datasets/corrected/compas/compas_ctgan_fake_only_corrected.csv",
      "datasets/corrected/compas/compas_ctgan_mixture_corrected.csv",
      "datasets/corrected/compas/compas_ctgan_mixture_full_corrected.csv",
      "datasets/corrected/compas/compas_great_fake_only_corrected.csv",
      "datasets/corrected/compas/compas_great_mixture_corrected.csv",
      "datasets/corrected/compas/compas_great_mixture_full_corrected.csv",
      "datasets/corrected/compas/compas_real_only_corrected.csv",
      "datasets/corrected/compas/compas_smote_mixture_corrected.csv",
      "datasets/corrected/compas/compas_smote_mixture_full_corrected.csv"
    )
  
  ids <- sub("_corrected.csv", replacement = "", x = sub(
    "datasets/corrected/compas/compas_", replacement = "", x = filenames
  )
  )
  
  task_list <- vector("list", length = length(filenames))
  for (i in seq_along(filenames)) {
    compas <- read_csv(filenames[i])
    # TODO: COMPAS data: Preprocess properly, also look in Dragos Code 
    #   => summarize some columns, delete others, turn into factor variables, and so on
    
    compas_subset = select(compas, -fake)
    task = as_task_classif(compas_subset, target = "Risk", id = ids[i])#$filter(sample(1:nrow(adult), 1000, replace=FALSE))
    task$col_roles$pta = c("sex", "race")
    # QUESTION: mlr3fairness: Understand what mlr3fairness does with multiple protected attributes
    task_list[[i]] <- task
  }
}

#----------------------------------#
#### 2. Define learners
#----------------------------------#

learner_rpart = lrn("classif.rpart", predict_type = "prob")
learner_rpart$param_set$values$maxdepth = to_tune(1, 10)
learner_rpart$param_set$values$minsplit = to_tune(15, 25)

learner_kknn = lrn("classif.kknn", predict_type = "prob")
learner_kknn$param_set$values$k = to_tune(1, 20)

learner_log_reg = lrn("classif.log_reg", predict_type = "prob")
learner_log_reg$param_set$values$maxit = to_tune(p_dbl(20, 30))

learner_nnet = lrn("classif.nnet", predict_type = "prob")
learner_nnet$param_set$values$size = to_tune(2, 10)

learner_ranger = lrn("classif.ranger", predict_type = "prob")
learner_ranger$param_set$values$max.depth = to_tune(1, 10)
#learner_ranger$param_set$values$mtry = to_tune(1, 3)
learner_ranger$param_set$values$num.trees = to_tune(50, 500)

learner_xgboost = lrn("classif.xgboost", predict_type = "prob")
#learner_xgboost$param_set$values$eta = to_tune(p_dbl(1e-5, 1, logscale = TRUE))
learner_xgboost$param_set$values$max_depth = to_tune(1, 10)
learner_xgboost$param_set$values$nrounds = to_tune(50, 500)

lrn_list <-
  list(learner_rpart,
       #      learner_kknn,
       learner_log_reg,
       #     learner_nnet,
       learner_ranger
       #,    learner_xgboost
  )

#----------------------------------#
#### 3. Define AutoTuners
#----------------------------------#


at_list <- vector("list", length = length(lrn_list))
for (i in seq_along(lrn_list)) {
  at = AutoTuner$new(
    learner = lrn_list[[i]],
    resampling = resampling_inner,
    measure = measure,
    terminator = terminator,
    tuner = tuner,
    store_models = TRUE
  )
  at_list[[i]] <- at
}

#----------------------------------#
#### 4. Carry out nested Resampling
#----------------------------------#

if(FALSE){
  at <- at_list[[1]]
  task <- task_list[[1]]
  
  rr = resample(
    task = task,
    learner = at,
    resampling = resampling_outer,
    store_models = TRUE
  )
  
  rr
  extract_inner_tuning_results(rr)
  #rr$score()
  rr$aggregate()
  
  #----------------------------------#
  #### 5. Evaluate fairness metrics for NR
  #----------------------------------#
  
  #rr$score(my_msrs)
  rr$aggregate(my_msrs)
  
  compare_metrics(rr, my_msrs)
  
  
  # Groupwise metrics
  meas = groupwise_metrics(msr("classif.tpr"), task)
  meas2 = groupwise_metrics(msr("classif.acc"), task)
  rr$score(meas)
  rr$score(meas2)
  
  compare_metrics(rr, meas)
  
  # Not nested resampling - for showing predicted probs and conf matrices
  # QUESTION: Why doesn't that work for nested resampling? Should work for CV at least?
  at$train(task)
  at$tuning_instance$result
  
  predictions = at$predict(task)
  fairness_prediction_density(predictions, task)
  compare_metrics(predictions, msrs(c("fairness.fpr", "fairness.tpr")), task)
  fairness_tensor(predictions, task = task, normalize = "none")
}

#----------------------------------#
#### 6. Benchmark comparing learners and tasks
#----------------------------------#

if(benchmark){
  # learner$param_set$values$maxdepth = 5
  # learner$param_set$values$minsplit = 25
  lgr::get_logger("mlr3")$set_threshold("warn")
  design = benchmark_grid(
    tasks = task_list,
    #learners = at,
    learners = at_list,
    #learners = lrns(c("classif.ranger", "classif.rpart"), predict_type = "prob"),
    #resamplings = rsmps("cv", folds = 3)
    resamplings = resampling_outer #list(resampling_inner, resampling_outer)
  )
  
  
  progressr::with_progress({bmr = benchmark(design)})
  # fairness_prediction_density(bmr)
  
  save(bmr, file=paste0("results/",file_out,"_bmr.RData"))
  # load(file=paste0("results/",file_out,"_bmr.RData"))
  
  pdf(paste0("plots/",file_out,"_fpr.pdf"), width=12, height=8)
  autoplot(bmr, measure = msr("fairness.fpr"))
  dev.off()
  
  pdf(paste0("plots/",file_out,"_acc.pdf"), width=12, height=8)
  autoplot(bmr, measure = msr("classif.acc"))
  dev.off()
  
  pdf(paste0("plots/",file_out,"_tradeoff_fpr.pdf"), width=12, height=8)
  fairness_accuracy_tradeoff(bmr, msr("fairness.fpr"))
  dev.off()
  
  pdf(paste0("plots/",file_out,"_tradeoff_tpr.pdf"), width=12, height=8)
  fairness_accuracy_tradeoff(bmr, msr("fairness.tpr"))
  dev.off()
  
  pdf(paste0("plots/",file_out,"_metrics.pdf"), width=16, height=8)
  compare_metrics(bmr, my_msrs)
  dev.off()
  
  # # Can we get uncertainty estimates from benchmark()?
  # # Yes:
  # bmr$score()[,sd_ce:=sd(classif.ce),by=list(task_id, learner_id)]
  # bmr$score()[,mean_ce:=mean(classif.ce),by=list(task_id, learner_id)]
  # blub <- bmr$score()[,c("mean_ce", "sd_ce"):=list(mean(classif.ce), sd(classif.ce)),by=list(task_id, learner_id)][,.(task_id, learner_id, mean_ce, sd_ce)]
  scores <- bmr$score(measures = my_msrs_short)#[,mean_ce:=mean(classif.ce),by=list(task_id, learner_id)]
  
  scores[,c("mean_acc", "sd_acc",
            "mean_auc", "sd_auc",
            "mean_DP", "sd_DP",
            "mean_EO", "sd_EO",
            "mean_CUAE", "sd_CUAE"):=
           list(mean(classif.acc), sd(classif.acc),
                mean(classif.auc), sd(classif.auc),
                mean(fairness.pp), sd(fairness.pp),
                mean(fairness.equalized_odds), sd(fairness.equalized_odds),
                mean(fairness.predictive_parity, na.rm=TRUE), sd(fairness.predictive_parity, na.rm=TRUE)),
         by=list(task_id, learner_id)]
  scores_select <- scores[,.(learner_id,task_id, mean_acc, sd_acc,
                             mean_auc, sd_auc,
                             mean_DP, sd_DP,
                             mean_EO, sd_EO,
                             mean_CUAE, sd_CUAE)]
  scores_res <- unique(scores_select)
  
  # scores_res_short <- scores_res[c(20,21,9,18,27),]
  scores_res_short <- scores_res[c(27,12,3,18,9,21),]
  scores_res_short <- scores_res[c(21,9,18,12,27),]
  xtable(scores_res_short, digits=3)
  
  # unique(bmr$score()[,sd_ce:=sd(classif.ce),by=list(task_id, learner_id)][,.(task_id, learner_id, sd)])
  # unique(blub)
  # bmr_clone <- bmr$clone(deep=TRUE)
  #bmr$filter(task_ids = c("ctgan_mixture_full","great_fake_only", "real_only"))#, learner_ids =  "classif.ranger.tuned")
  #bmr$filter(task_ids = c("ctgan_mixture_full","smote_mixture_full", "real_only"))
  bmr$filter(task_ids = c("ctgan_mixture_full","smote_mixture_full", "real_only", "great_mixture_full"), 
             learner_ids =  c("classif.ranger.tuned","classif.log_reg.tuned"))
  
  # autoplot(bmr, measure = msr("fairness.eod"))
  # autoplot(bmr, measure = msr("fairness.cv"))
  # autoplot(bmr, measure = msr("fairness.pp"))
  # autoplot(bmr, measure = msr("classif.acc"))  
  # autoplot(bmr, measure = msr("classif.auc"))  
  # fairness_accuracy_tradeoff(bmr, msr("fairness.eod"))
  # fairness_accuracy_tradeoff(bmr, msr("fairness.cv"))
  # fairness_accuracy_tradeoff(bmr, msr("fairness.pp"))
  
  res <- compare_metrics(bmr, my_msrs_short)# + scale_color_manual(values = c("#FF0000", "#0000FF", "#00FF00", "#FFFF00"),  # Specify colors for each group
  #                          labels = c("Custom Name 1", "Custom Name 2", "Custom Name 3", "Custom Name 4"))  # Specify custom names for each group
  res$data[res$data$variable=="fairness.pp",3] <- "f.DP"
  res$data[res$data$variable=="fairness.predictive_parity",3] <- "f.CUAE"
  res$data[res$data$variable=="classif.auc",3] <- "AUC"
  res$data[res$data$variable=="classif.acc",3] <- "ACC"
  res$data[res$data$variable=="fairness.equalized_odds",3] <- "f.EO"
  pdf(paste0("plots/",file_out,"_metrics_short.pdf"), width=8, height=4)
  res
  dev.off()
  # QUESTION: Super weird, is fairness.pp now demographic parity?
  
  
  wide_df <- pivot_wider(res$data, names_from = variable, values_from = value)
  xtable(wide_df[c(5,6,2,4,8),], digits=3)
  
  
  
}

#----------------------------------#
#### 7. Evaluate fairness metrics on original data
#----------------------------------#

if(eval_orig){
  
  eval_metrics <- data.frame(matrix(0, ncol=length(names(my_msrs)) + 2, nrow=length(at_list)*length(task_list)))
  colnames(eval_metrics) <- c("at", "task", names(my_msrs))
  
  # task_test <- task_list[[5]] 
  # # FIXME: That is now in-sample for some data sets! Make proper clean test set
  # # in this version, real_only is getting off far too good
  
  pred_list <- vector("list", length = length(at_list)*length(task_list))
  
  for(i in seq_len(length(at_list))){
    for(j in seq_len(length(task_list))){
      at <- at_list[[i]]
      task <- task_list[[j]]
      
      at$train(task)
      predictions = at$predict(task_test)
      pred_list[[((i-1)*length(task_list)+j)]] <- predictions
      # fairness_prediction_density(predictions, task_test)
      # compare_metrics(predictions, msrs(c("fairness.fpr", "fairness.tpr")), task_test)
      # fairness_tensor(predictions, task = task_test, normalize = "none")
      # How can we change the threshold in mlr3?
      # Answer: like this:
      # predictions$set_threshold(0.4)
      # TODO: How can we integrate this somehow, finding the best threshold first?
      # fairness_accuracy_tradeoff(predictions, msr("fairness.tpr"), task = task_test)
      eval_metrics[((i-1)*length(task_list)+j),3:ncol(eval_metrics)] <- predictions$score(my_msrs, task=task_test)
      eval_metrics[((i-1)*length(task_list)+j),1] <- at$id
      eval_metrics[((i-1)*length(task_list)+j),2] <- task$id
    }
  }
  
  save(eval_metrics, pred_list, file=paste0("results/",file_out_test,"_eval_metrics.RData"))
  #  load(file=paste0("results/",file_out_test,"_eval_metrics.RData"))
  #  predictions <- pred_list[[((i-1)*7+j)]]
  #  predictions <- pred_list[[((i-1)*length(task_list)+j)]]
  #  Berkeley: Only 14 different predicted probs..
  #  table(predictions$prob[,1])
  
  
  # German: Perhaps ctgan_mixture_full with ranger could be used for the paper: 
  #   Better AUC than real_only 
  #     & better EOD 
  #     & DP (aka CV, rendered as pp) 
  #     & PP (which should be named "Conditional use accuracy equality")
  #   Close competitor: Smote mixture full
  
  eval_short <- eval_metrics[,c(1,2,3,4,8,9,13)]
  report_nums <- eval_short[c(16,21,24,25,27),]
  report_nums <- eval_short[c(21,24,25,27,19,22),]
  xtable(report_nums, digits=3)
}