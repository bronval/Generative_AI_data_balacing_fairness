library(mgcv)
library(fairmodels)
library(DALEX)
library(readr)
library(dplyr)
library(ranger)
set.seed(940984) # 940984

save_plots <- TRUE
height <- 5

#----------------------------------#
#### 1. Load data sets
#----------------------------------#

usecase <- "adult"
smote <- FALSE

if(usecase=="berkeley"){
  berkeley <- read_csv("datasets/real/berkeley.csv")
  berkeley$Major <- factor(berkeley$Major)
  berkeley$Gender <- factor(berkeley$Gender)
  berkeley$Admission <- factor(berkeley$Admission)
  
  berkeley_corrected <- read_csv("datasets/corrected/berkeley_corrected.csv")
  berkeley_corrected$Major <- factor(berkeley_corrected$Major)
  berkeley_corrected$Gender <- factor(berkeley_corrected$Gender)
  berkeley_corrected$Admission <- factor(berkeley_corrected$Admission)
  berkeley_corrected$fake <- factor(berkeley_corrected$fake)
  berkeley_corrected$pred_label <- factor(berkeley_corrected$pred_label)
  
  
  table(berkeley_corrected$fake)
  table(berkeley_corrected$Gender)
  table(berkeley$Gender)
  table(berkeley$Year)
  
  #berkeley$PA <- berkeley$Gender
  #berkeley_corrected$PA <- berkeley_corrected$Gender
  
  dat_real <- berkeley %>% select(-Year) #%>% select(-Gender) 
  dat_corrected <- berkeley_corrected %>% select(-Year) %>% select(-fake) %>% select(-pred_label) #%>% select(-Gender) 
  formula_mod <- "Admission ~ ."
}

if(usecase=="adult"){
  
  smote <- TRUE
  randomforest <- FALSE
  
  adult <- read_csv("datasets/real/adult.csv")
  adult$workclass <- factor(adult$workclass)
  adult$education <- factor(adult$education)
  adult$marital.status <- factor(adult$marital.status)
  adult$occupation <- factor(adult$occupation)
  adult$relationship <- factor(adult$relationship)
  adult$race <- factor(adult$race)
  adult$Gender <- factor(adult$sex)
  adult$native.country <- factor(adult$native.country)
  adult$income <- factor(adult$income)
  
  
  adult_corrected <- read_csv("datasets/corrected/adult_corrected.csv")
  adult_corrected$workclass <- factor(adult_corrected$workclass)
  adult_corrected$education <- factor(adult_corrected$education)
  adult_corrected$marital.status <- factor(adult_corrected$marital.status)
  adult_corrected$occupation <- factor(adult_corrected$occupation)
  adult_corrected$relationship <- factor(adult_corrected$relationship)
  adult_corrected$race <- factor(adult_corrected$race)
  adult_corrected$Gender <- factor(adult_corrected$sex)
  adult_corrected$native.country <- factor(adult_corrected$native.country)
  adult_corrected$income <- factor(adult_corrected$income)
  
  adult_smote <- read_csv("datasets/corrected/adult_smote_corrected.csv")
  adult_smote$workclass <- factor(adult_smote$workclass)
  adult_smote$education <- factor(adult_smote$education)
  adult_smote$marital.status <- factor(adult_smote$marital.status)
  adult_smote$occupation <- factor(adult_smote$occupation)
  adult_smote$relationship <- factor(adult_smote$relationship)
  adult_smote$race <- factor(adult_smote$race)
  adult_smote$Gender <- factor(adult_smote$sex)
  adult_smote$native.country <- factor(adult_smote$native.country)
  adult_smote$income <- factor(adult_smote$income)
  
  table(adult$Gender)
  table(adult_corrected$Gender)
  table(adult_smote$Gender)
  table(adult$race)
  table(adult_corrected$race)
  table(adult_smote$race)
  
  dat_real <- adult %>% select(-sex) 
  dat_corrected <- adult_corrected %>% select(-sex) %>% select(-pred_label) %>% select(-fake) 
  dat_smote <- adult_smote %>% select(-sex) %>% select(-workclass) %>% select(-pred_label) %>% select(-fake) 
  formula_mod <- "income ~ . - native.country - education - occupation - capital.gain - capital.loss"
  
  #TODO: Preprocess adult data as, e.g., https://github.com/dplecko/fairadapt/blob/main/jmlr-paper/real-data/adult/adult_preprocessing.R
}
#----------------------------------#
#### 2. Train models
#----------------------------------#

mod_dat_real <- glm(formula_mod, family = binomial, data = dat_real)
mod_dat_corrected <- glm(formula_mod , family = binomial, data = dat_corrected)

summary(mod_dat_real)
summary(mod_dat_corrected)

if(smote){
  mod_dat_smote <- glm(formula_mod , family = binomial, data = dat_smote)
  summary(mod_dat_smote)
}

if(randomforest){
  mod_dat_real <- ranger(formula_mod, data = dat_real, probability = TRUE)
  mod_dat_corrected <- ranger(formula_mod, data = dat_corrected, probability = TRUE)
  if(smote){
    mod_dat_smote <- ranger(formula_mod, data = dat_smote, probability = TRUE)
  }
}

#----------------------------------#
#### 3. Classical fairML metrics ####
#----------------------------------#


# create explainer(s)

# numeric y for explain function
if(usecase=="berkeley"){
  y_numeric_dat_real <- as.numeric(dat_real$Admission)-1
  y_numeric_dat_corrected <- as.numeric(dat_corrected$Admission)-1
  explainer_dat_real <- DALEX::explain(mod_dat_real, 
                                       data = dat_real[,1:2], 
                                       y = y_numeric_dat_real)
  explainer_dat_corrected <- DALEX::explain(mod_dat_corrected, 
                                            data = dat_corrected[,1:2], 
                                            y = y_numeric_dat_corrected)
  priv <- "M"
}
if(usecase=="adult"){
  y_numeric_dat_real <- as.numeric(dat_real$income)-1
  y_numeric_dat_corrected <- as.numeric(dat_corrected$income)-1
  y_numeric_dat_smote <- as.numeric(dat_smote$income)-1
  explainer_dat_real <- DALEX::explain(mod_dat_real, 
                                       data = dat_real, 
                                       y = y_numeric_dat_real)
  explainer_dat_corrected <- DALEX::explain(mod_dat_corrected, 
                                            data = dat_corrected, 
                                            y = y_numeric_dat_corrected)
  explainer_dat_smote <- DALEX::explain(mod_dat_smote, 
                                        data = dat_smote, 
                                        y = y_numeric_dat_smote)
  priv <- "Male"
}



# fairness check  

epsilon <- 0.9
fobject_dat_real <- fairness_check(explainer_dat_real,
                                   protected = dat_real$Gender,
                                   label="logit dat_real",
                                   privileged = priv, epsilon=epsilon)

fobject_dat_corrected <- fairness_check(explainer_dat_corrected,
                                        protected = dat_corrected$Gender,
                                        label="logit dat_corrected",
                                        privileged = priv, epsilon=epsilon)


print(fobject_dat_real)
print(fobject_dat_corrected)

if(smote){
  fobject_dat_smote <- fairness_check(explainer_dat_smote,
                                      protected = dat_smote$Gender,
                                      label="logit dat_smote",
                                      privileged = priv, epsilon=epsilon)
  print(fobject_dat_smote)
}


# if(save_plots){
#   pdf("plots/fobject_dat_real.pdf", width=height, height=height)
# }
plot(fobject_dat_real)
# dev.off()

# if(save_plots){
#   pdf("plots/fobject_dat_corrected.pdf", width=height, height=height)
# }
plot(fobject_dat_corrected)
# dev.off()
# 
plot(fobject_dat_smote)

# Numbers are here:
fobject_dat_real$groups_data

# "Total loss" as computed by print.fairness_object
sum(abs(1-fobject_dat_real$fairness_check_data$score))
sum(abs(1-fobject_dat_corrected$fairness_check_data$score))

# Number of "passes" as computed by print.fairness_object
sum(epsilon < fobject_dat_real$fairness_check_data$score & 1/epsilon > fobject_dat_real$fairness_check_data$score)
sum(epsilon < fobject_dat_corrected$fairness_check_data$score & 1/epsilon > fobject_dat_corrected$fairness_check_data$score)
