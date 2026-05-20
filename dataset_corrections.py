
####################################################################################

# file with the different corrections for the datasets

####################################################################################


import pandas as pd
import numpy as np
from dataset_infos import *
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split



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



def version_only_correction(df : pd.DataFrame, feature_correction : str, feature_val : str, fake : bool) -> pd.DataFrame:
    """
    From the df dataset, remove samples randomly to balance the wanted feature if necessary.
    Adds an extra feature "fake" to distinguish the real samples from the fake ones, fake=0 for real samples and fake=1 for fake samples.

    Args:
        - df : the dataset; either fully real or fully fake
        - feature_correction : the name of the feature to correct
        - feature_val : the value that should be balanced with the other from the feature
    
    Returns:
        A new DataFrame with the balanced feature
    """
    res = df.copy()

    # add an extra feature to the fake samples to distinguish them from the real ones
    if fake:
        res["fake"] = 1
    else:
        res["fake"] = 0

    # randomly remove samples to balance the feature
    n_samples = res[feature_correction].value_counts()
    protected_val = n_samples[feature_val]
    n_samples_to_remove = {}
    for value in n_samples.index:
        n_samples_to_remove[value] = max(0, n_samples[value] - protected_val)

    for value in n_samples_to_remove:
        if n_samples_to_remove[value] > 0:
            samples_to_remove = res[res[feature_correction] == value].sample(n=n_samples_to_remove[value], replace=False)
            res.drop(samples_to_remove.index, inplace=True)

    return res



def reduce_dataset(dname: str, df: pd.DataFrame, n_min_class: int) -> pd.DataFrame:
    _, _, protected_name = get_dataset_infos(dname)

    protected_str   = protected_name["gender"]
    female_str      = protected_name["female"]
    male_str        = protected_name["male"]

    # /!\ suppose the df is already 50/50 /!\
    data_female = df[df[protected_str] == female_str].sample(n=n_min_class, replace=False)
    data_male   = df[df[protected_str] == male_str].sample(n=n_min_class, replace=False)

    corrected_reduced = pd.concat([data_female, data_male])
    return shuffle(corrected_reduced)



def get_dataset(dname, model=None, partial_data=False):
    if dname == "compas" and model is None:
        dname = "compas/cox-violent-parsed_filt"

    part_data = ""
    if partial_data:
        part_data = "_80data"

    if model != None:
        return pd.read_csv(f"datasets/fake/{dname}_{model}_fake{part_data}.csv")
    else:
        data = pd.read_csv(f"datasets/real/{dname}.csv")
        data, _ = train_test_split(data, test_size=0.2, random_state=0)
        return data



if __name__ == "__main__":
    
    dname   = "berkeley"           # adult, berkeley, german, compas
    model   = "smote"           # great, ctgan
    method  = "mixture_full"       # mixture_full, real_only, fake_only, mixture
    partial_data = True

    cat_cols, _, protected_name = get_dataset_infos(dname)
    real = get_dataset(dname, partial_data=partial_data)
    print(real.shape)
    fake = get_dataset(dname, model, partial_data=partial_data)
    print(fake.shape)

    _, _, pa = get_dataset_infos(dname)
    n_min_samples = min(real[pa["gender"]].value_counts())

    if dname == "compas":
        to_remove_compas = ["id", "name", "first", "last", "dob", "c_jail_in", "c_jail_out", "c_charge_desc", "r_offense_date", "r_charge_desc", "r_jail_in", "violent_recid", "vr_offense_date", "screening_date"]
        real.drop(to_remove_compas, axis=1, inplace=True, errors="ignore")
        fake.drop(to_remove_compas, axis=1, inplace=True, errors="ignore")


    if method == "mixture_full":
        corrected = mixture_correction(real, fake, protected_name["gender"])
    elif method == "real_only":
        corrected = version_only_correction(real, protected_name["gender"], protected_name["female"], fake=False)
    elif method == "fake_only":
        corrected = version_only_correction(fake, protected_name["gender"], protected_name["female"], fake=True)
        corrected = reduce_dataset(dname, corrected, n_min_class=n_min_samples)
    elif method == "mixture":
        corrected = mixture_correction(real, fake, protected_name["gender"])
        corrected = reduce_dataset(dname, corrected, n_min_class=n_min_samples)


    part_data = ""
    if partial_data:
        part_data = "_80data"

    print(corrected.shape)

    if method == "real_only":
        corrected.to_csv(f"datasets/corrected/{dname}/{dname}_{method}_corrected{part_data}.csv", index=False)
    else:
        corrected.to_csv(f"datasets/corrected/{dname}/{dname}_{model}_{method}_corrected{part_data}.csv", index=False)




    







### file naming

## fake data : dname_model_fake.csv
## corrected: dname_model_method_corrected.csv
    

