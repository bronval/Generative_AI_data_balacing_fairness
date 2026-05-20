#############################################
#
# Use the corrected datasets
# to train basic machine learning models
#
#############################################



### IMPORTS ###

import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from datasets import load_dataset
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score, f1_score


#################
### CONSTANTS ###
#################


CAT_COLS_ADULT = ["workclass", "education", "marital.status", "occupation", "relationship", "race", "sex", "native.country"]  # note: "income" not included as it is the target
CAT_COLS_BERKELEY = ["Year", "Major", "Gender"]  # note: "Admission" not included as it is the target
CAT_COL_GERMAN = ["Sex", "Housing", "Saving accounts", "Purpose"]
CAT_COL_COMPAS = ["sex", "age_cat", "race", "c_charge_degree", "r_charge_degree", "vr_charge_degree", "vr_charge_desc", "type_of_assessment", "score_text", "v_type_of_assessment", "v_score_text"]


####################################
### DATASET CORRECTION FUNCTIONS ###
####################################


def mixture_correction(real : pd.DataFrame, fake : pd.DataFrame, feature_correction : str) -> pd.DataFrame:
    """
    Adds samples from the fake dataset to the real dataset in order to balance the wanted feature.
    An extra feature "fake" is added to distinguish the real samples from the fake ones, fake=0 for real samples and fake=1 for fake samples.

    Args:
        - real : the real dataset
        - fake : the fake dataset
        - feature_correction : the name of the feature to correct
    
    Returns:
        A new DataFrame with the balanced feature
    """

    res = real.copy()

    # add an extra feature to the real samples to distinguish them from the fake ones
    res["fake"] = 0

    # get the number of samples to add for each value of the feature
    n_samples = real[feature_correction].value_counts()
    max_count = n_samples.max()
    n_samples_to_add = {}
    for value in n_samples.index:
        n_samples_to_add[value] = max_count - n_samples[value]
    
    # add samples to the real dataset
    for value in n_samples_to_add:
        if n_samples_to_add[value] > 0:
            fake_to_add = fake[fake[feature_correction] == value].sample(n=n_samples_to_add[value], replace=False)
            fake.drop(fake_to_add.index, inplace=True)  # remove the samples to avoid duplicates

            # add an extra feature to the fake samples to distinguish them from the real ones
            fake_to_add["fake"] = 1

            res = pd.concat([res, fake_to_add])

    return shuffle(res) # shuffle to avoid any unwanted effect due to the order of the samples



def version_only_correction(df : pd.DataFrame, feature_correction : str, fake : bool) -> pd.DataFrame:
    """
    From the df dataset, remove samples randomly to balance the wanted feature if necessary.
    Adds an extra feature "fake" to distinguish the real samples from the fake ones, fake=0 for real samples and fake=1 for fake samples.

    Args:
        - df : the dataset; either fully real or fully fake
        - feature_correction : the name of the feature to correct
    
    Returns:
        A new DataFrame with the balanced feature
    """
    res = df.copy()

    # add an extra feature to the fake samples to distinguish them from the real ones
    if fake:
        res[df] = 1
    else:
        res[df] = 0

    # randomly remove samples to balance the feature
    n_samples = res[feature_correction].value_counts()
    max_count = n_samples.max()
    n_samples_to_remove = {}
    for value in n_samples.index:
        n_samples_to_remove[value] = max_count - n_samples[value]
    
    for value in n_samples_to_remove:
        if n_samples_to_remove[value] > 0:
            samples_to_remove = res[res[feature_correction] == value].sample(n=n_samples_to_remove[value], replace=False)
            res.drop(samples_to_remove.index, inplace=True)

    return res



################################
### MODEL TRAINING FUNCTIONS ###
################################


def preprocess_dataset(dataset : pd.DataFrame, cat_features : list, target_feature_name : str, test_size : float =0.25) -> pd.DataFrame:
    """
    Preprocess the dataset to make it usable by the models.
    Transforms categorical features into numerical features with one-hot encoding.
    Splits the dataset into train and test sets.

    Args:
        - dataset : the dataset to preprocess
        - cat_features : the list of categorical features
    
    Returns:
        A new DataFrame with the preprocessed dataset
    """

    res = dataset.copy()
    res.drop("fake", axis=1, inplace=True, errors="ignore")  # remove the fake indicator to avoid any impact on the model

    # one-hot encoding for categorical features
    one_hot = pd.get_dummies(res[cat_features], columns=cat_features, drop_first=True)
    res.drop(cat_features, axis=1, inplace=True)
    res = pd.concat([res, one_hot], axis=1)

    # train-test split
    y = res[target_feature_name]
    X = res.drop(target_feature_name, axis=1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)
    return X_train, X_test, y_train, y_test



def train_model(model, X_train : pd.DataFrame, y_train : pd.DataFrame, X_test : pd.DataFrame, y_test : pd.DataFrame):
    """
    Trains and tests the given model.
    Evaluates the trained model with accuracy and F1-score.

    Args:
        - model : the model to train
        - X_train : the training set
        - y_train : the training labels
        - X_test : the test set
        - y_test : the test labels
    
    Returns:
        The trained model
    """
    
    # train the model
    model.fit(X_train, y_train)

    # test the model
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc*100:.3f}%")
    # f1 = f1_score(y_test, y_pred)
    # print("F1-score:", f1)

    return model



### MAIN ###


def main():

    ### UNCOMMENT THIS PART FOR GREAT DATASETS

    # dataset info
    dataset_name = "compas"
    cat_cols = CAT_COL_COMPAS
    target_feature = "is_violent_recid"
    protected_feature = "sex"
    dataset_correction_method = "mixture"  # "mixture", "fake_only", "real_only", "none"

    ## load the datasets
    # real = load_dataset('scikit-learn/adult-census-income', split="train").to_pandas()
    # real = pd.read_csv("datasets/real/berkeley.csv")
    real = pd.read_csv("datasets/real/compas/cox-violent-parsed_filt.csv")
    # fake = pd.read_csv("datasets/fake/adult_female_fake.csv")
    # fake = pd.read_csv("datasets/fake/berkeley_female_fake.csv")
    fake = pd.read_csv("datasets/fake/compas_female_fake.csv")

    to_remove_compas = ["id", "name", "first", "last", "dob", "c_jail_in", "c_jail_out", "c_charge_desc", "r_offense_date", "r_charge_desc", "r_jail_in", "violent_recid", "vr_offense_date", "screening_date"]
    real.drop(to_remove_compas, axis=1, inplace=True)
    fake.drop(to_remove_compas, axis=1, inplace=True)

    ## get corrected dataset
    corrected = None
    if dataset_correction_method == "mixture":
        corrected = mixture_correction(real, fake, protected_feature)
    elif dataset_correction_method == "fake_only":
        corrected = version_only_correction(fake, protected_feature, fake=True)
    elif dataset_correction_method == "real_only":
        corrected = version_only_correction(real, protected_feature, fake=False)
    elif dataset_correction_method == "none":
        corrected = real


    ### UNCOMMENT THIS PART FOR SMOTE DATASETS

    # corrected = pd.read_csv("datasets/corrected/smote_adult.csv")
    # cat_cols = CAT_COLS_ADULT
    # target_feature = "income"
    # dataset_name = "adult_smote"


    ### TRAINING PART

    ## preprocess the dataset
    X_train, X_test, y_train, y_test = preprocess_dataset(corrected, cat_cols, target_feature)

    ## create the model
    model = DecisionTreeClassifier(max_depth=7)
    model = train_model(model, X_train, y_train, X_test, y_test)

    ## save the model
    with open(f"trained_models/decisionTree_{dataset_name}_{datetime.today().strftime('%d-%m-%Y %H:%M:%S')}.pkl", "wb") as file:
        pickle.dump(model, file)
        print("Model saved")

    ## load the model
    # with open("trained_models/decisionTree_berkeley_27-11-2023 16:32:18.pkl", "rb") as file:
    #     model = pickle.load(file)
    #     print("Model loaded")

    ## label the whole dataset with the model
    to_pred_train, to_pred_test, _, _ = preprocess_dataset(corrected, cat_cols, target_feature, test_size=0.1)  # can not use test_size=0, so concat them directly after
    to_pred = pd.concat([to_pred_train, to_pred_test])
    pred = model.predict(to_pred)
    corrected["pred_label"] = pred
    corrected.to_csv(f"datasets/corrected/{dataset_name}_corrected.csv", index=False)





if __name__ == "__main__":

    # IMPORTANT 
    # consider only adult dataset for now
    # more general will be written later to use other datasets and models


    main()


    # note: Decision tree for berkeley is at 67% accuracy, which may be a bit low








### ORGANIZATION ###

## METHODS ##
#    (A) complete real data with fake data up to 50/50 for the protected feature    --> mixture correction
#    (B) consider only fake data with 50/50 for the protected feature               --> fake only correction
#    (C) reduce real data to 50/50 for the protected feature                        --> real only correction
#    (D) consider full real data without any operation on them                      --> no correction 


## DATASETS ##
#    (A) adult income
#    (B) berkeley admission
#    (C) german credit
#    (D) compas


## GENERATIVE MODELS ##
#    (A) GReaT (with distil-gpt2)
#    (B) GReaT (with ?)
#    (C) CTGAN
#    (D) SMOTE
#    (E) additional: oversampling, undersampling, ...


## CLASSIFICATION MODELS ##
#    (A) decision tree








