########################################################################
#
# data generation based on GReaT (https://arxiv.org/abs/2210.06280), CTGAN (https://proceedings.neurips.cc/paper/2019/hash/254ed7d2de3b23ab10936522dd547b78-Abstract.html) and SMOTE (https://arxiv.org/abs/1106.1813)
#
########################################################################


import pandas as pd
import numpy as np
from be_great import GReaT
from imblearn.over_sampling import SMOTENC, SMOTEN
from train_models import CAT_COLS_ADULT, CAT_COLS_BERKELEY, CAT_COL_GERMAN, CAT_COL_COMPAS
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.preprocessing import OneHotEncoder
from datasets import load_dataset
import pickle
from ctgan import CTGAN
from dataset_infos import *


def smote_cat(data, protected_feature, k_neighbors=5):
    y = data[protected_feature]
    X = data.drop(protected_feature, axis=1)

    smote = SMOTEN(k_neighbors=k_neighbors)
    X_res, y_res = smote.fit_resample(X, y)
    df = pd.concat([X_res, y_res], axis=1)

    real = df[:len(data)]
    real["fake"] = 0
    fake = df[len(data):]
    fake["fake"] = 1
    res = pd.concat([real, fake], axis=0)

    return shuffle(res)



def smote(data: pd.DataFrame, categorical_features: list, protected_feature: str, k_neighbors: int = 5, onehot_needed=False) -> pd.DataFrame:
    """
    Train a SMOTE model on the given dataset and return the resampled dataset.

    Args:
        - data : the dataset to train on
        - categorical_features : the list of categorical features
        - protected_feature : the name of the protected feature
        - k_neighbors : the number of neighbors to consider, default=5

    Returns the trained SMOTE model 
    """
    # remove the protected feature from the categorical features
    is_cat = False
    if protected_feature in categorical_features:
        categorical_features.remove(protected_feature)
        is_cat = True

    y = data[protected_feature]
    X = data.drop(protected_feature, axis=1)

    # pass the protected feature to numbers for SMOTENC
    if is_cat:
        counter = 0
        mapping = {}
        revese_mapping = {}
        for val in y.unique():
            mapping[val] = counter
            revese_mapping[counter] = val
            counter += 1
        y = y.replace(mapping)
    
    if onehot_needed:
        og_features = list(X.columns)
        onehot = OneHotEncoder(dtype=int, handle_unknown="ignore")
        X = onehot.fit_transform(X).toarray()
        X = pd.DataFrame(X, columns=onehot.get_feature_names_out())
        categorical_features = list(X.columns)
        categorical_features.remove("Year_1973") # for berkeley, since all data are categorical, consider the year appart since it is only 1973 in the values

    smote = SMOTENC(categorical_features, k_neighbors=k_neighbors)

    X_res, y_res = smote.fit_resample(X, y)

    # convert back the protected feature to its original values
    if onehot_needed:
        print(X_res)
        X_res = onehot.inverse_transform(X_res)
        X_res = pd.DataFrame(X_res, columns=og_features)
        print(X_res[10210:])

    if is_cat:
        y_res = y_res.replace(revese_mapping)

    df = pd.concat([X_res, y_res], axis=1)

    # label the new samples as fake
    real = df[:len(data)]
    real["fake"] = 0
    fake = df[len(data):]
    fake["fake"] = 1
    res = pd.concat([real, fake], axis=0)

    return shuffle(res)



def train_ctgan(data: pd.DataFrame, model_name : str, discrete_columns: list, epochs: int=200):
    # https://github.com/sdv-dev/CTGAN
    
    # data, _ = train_test_split(data, test_size=0.2)
    ctgan = CTGAN(epochs=epochs, cuda=True, verbose=True)
    ctgan.fit(data, discrete_columns)

    with open(f"trained_models/ctgan_{model_name}.pkl", "wb") as f:
        pickle.dump(ctgan, f)
    
    return ctgan



def train_great(data: pd.DataFrame, model_name : str, save_folder_checkpoint : str, epochs : int =200, test_size: float =0.2, learning_rate: float =5e-5) -> GReaT:
    """
    Train a GReaT model on the given dataset.

    Args:
        - data : the dataset to train on
        - model_name : the name of the model to save
        - save_folder_checkpoint : the folder to save the model checkpoints
        - epochs : the number of epochs to train the model, default=200
        - test_size : the size of the test set, default=0.2

    Returns the trained GReaT model
    """
    # dataset, _ = train_test_split(data, test_size=test_size)
    dataset = data

    great = GReaT("distilgpt2",
                  epochs=epochs,
                  save_steps=20000,         # note: should not be too low as it uses a lot of memory
                  logging_steps=1000,
                  batch_size=16,
                  experiment_dir=save_folder_checkpoint,
                  learning_rate=learning_rate,
                  use_cpu=False
                  )
    
    trainer = great.fit(dataset)
    great.save(f"trained_models/great_{model_name}")

    return great



def generate_data(model_name: str, data_name: str, n_samples:int=1000, start_col: str = None, start_col_dist : dict = None) -> pd.DataFrame:
    """
    Generate data from a GReaT model.

    Args:
        - model_name : the name of the model to use
        - data_name : the name of the generated dataset
        - n_samples : the number of samples to generate, default=1000
        - start_col : the name of the column to start the generation with, default=None
        - start_col_distr : the distribution of the values of the start_col, default=None

    Returns the generated dataset
    """
    great = GReaT.load_from_dir(f"trained_models/great_{model_name}")
    samples = great.sample(n_samples, temperature=0.7, max_length=2000, start_col=start_col, start_col_dist=start_col_dist)
    samples.to_csv(f"datasets/fake/{data_name}", index=False)

    return samples



if __name__ == "__main__":


    to_remove_compas = ["id", "name", "first", "last", "dob", "c_jail_in", "c_jail_out", "c_charge_desc", "r_offense_date", "r_charge_desc", "r_jail_in", "violent_recid", "vr_offense_date", "screening_date"]


    ### SMOTE ###

    # data = load_dataset('scikit-learn/adult-census-income', split="train").to_pandas()
    # data.replace("?", np.nan, inplace=True)
    # data = pd.read_csv("datasets/real/german.csv", index_col=0)
    data = pd.read_csv("datasets/real/berkeley.csv")
    data, _ = train_test_split(data, test_size=0.2, random_state=0)
    print(data.shape)
    res = smote_cat(data, "Gender")
    # res = smote(data, CAT_COLS_BERKELEY, "Gender", onehot_needed=True)
    res.to_csv("datasets/fake/berkeley_smote_fake_80data.csv", index=False)

    # dname = "compas"
    # cat_cols, _, protected_name = get_dataset_infos(dname)

    # # data = pd.read_csv(f"datasets/real/{dname}.csv")
    # data = pd.read_csv("datasets/real/compas/cox-violent-parsed_filt.csv")
    # data.drop(to_remove_compas, axis=1, inplace=True, errors="ignore")

    # fill_with_common = ["days_b_screening_arrest", "c_days_from_compas", "r_days_from_arrest"]
    # fill_with_NAN = ["c_charge_degree", "r_charge_degree", "vr_charge_degree", "vr_charge_desc", "score_text", "v_score_text"]
    # data[fill_with_common] = data[fill_with_common].fillna(data[fill_with_common].mode().iloc[0])
    # data[fill_with_NAN] = data[fill_with_NAN].fillna("NAN")

    # res = smote(data, cat_cols, protected_name["gender"], onehot_needed=False)

    # res.to_csv(f"datasets/fake/{dname}_smote_fake.csv", index=False)



    ### CTGAN ###

    # data = pd.read_csv("datasets/real/compas/cox-violent-parsed_filt.csv")
    # data = pd.read_csv("datasets/real/german.csv", index_col=0)
    # data.drop(to_remove_compas, axis=1, inplace=True, errors="ignore")

    # model_name = "german"
    # discrete_columns = CAT_COLS_GERMAN
    # discrete_columns = []
    # for col in CAT_COLS_COMPAS:
    #     if col in data.columns:
    #         discrete_columns.append(col)

    # print(data.shape)
    # print(data.head(5))

    # epochs = 200

    # train_ctgan(data, model_name, discrete_columns, epochs=epochs)

    # with open(f"trained_models/ctgan_{model_name}.pkl", "rb") as file:
    #     ctgan = pickle.load(file)
    
    # cond_col = "Sex"
    # cond_val = "female"
    # fake = ctgan.sample(3000, condition_column=cond_col, condition_value=cond_val)
    # fake.to_csv(f"datasets/fake/{model_name}_ctgan_fake.csv", index=False)






    ### GREAT ###

    # NOTE: better to use CUDA to train and use the GReaT model

    # parameters for training

    # data = load_dataset('scikit-learn/adult-census-income', split="train").to_pandas()
    # data = pd.read_csv("datasets/real/german.csv", index_col=0)
    # data = pd.read_csv("datasets/real/compas/cox-violent-parsed_filt.csv")
    # model_name = "compas"
    # trainer_name = "trainer_adult"
    # epochs = 200

    # parameters for sampling
    # data_name = "compas_great_fake.csv"
    # n_samples = 30000

    # optional parameters for sampling (used to condition the generation)
    # start_col = "sex"
    # start_col_dist = {"Female" : 0.5, "Male" : 0.5}



    # great = train_great(data, model_name, trainer_name, epochs=epochs)

    # generate_data(model_name, data_name, n_samples=n_samples, start_col=start_col, start_col_dist=start_col_dist)

    print("---DONE---")




# note for number of epochs
# adult :       200
# german :      200
# berkeley :    100
# compas :      200



# important: SMOTE with berkeyley does not give good data 
# important: preprocessing needed for SMOTE with compas
