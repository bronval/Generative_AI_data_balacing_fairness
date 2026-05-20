
CAT_COLS_ADULT          = ["workclass", "education", "marital.status", "occupation", "relationship", "race", "sex", "native.country", "income"]
MIN_CLASS_SIZE_ADULT    = 10771
PROTECTED_NAME_ADULT    = {"gender" : "sex", "male": "Male", "female": "Female"}


CAT_COLS_BERKELEY       = ["Year", "Major", "Gender", "Admission"]
MIN_CLASS_SIZE_BERKELEY = 4321
PROTECTED_NAME_BERKELEY = {"gender" : "Gender", "male": "M", "female": "F"}


CAT_COLS_GERMAN         = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose", "Risk"]
MIN_CLASS_SIZE_GERMAN   = 310
PROTECTED_NAME_GERMAN   = {"gender" : "Sex", "male": "male", "female": "female"}


CAT_COLS_COMPAS         = ["sex", "age_cat", "race", "c_charge_degree", "r_charge_degree", "vr_charge_degree", "vr_charge_desc", "type_of_assessment", "score_text", "v_type_of_assessment", "v_score_text"]
MIN_CLASS_SIZE_COMPAS   = 3383
PROTECTED_NAME_COMPAS   = {"gender" : "sex", "male": "Male", "female": "Female"}



def get_dataset_infos(dname: str):
    if dname == "adult":
        return CAT_COLS_ADULT, MIN_CLASS_SIZE_ADULT, PROTECTED_NAME_ADULT
    elif dname == "berkeley":
        return CAT_COLS_BERKELEY, MIN_CLASS_SIZE_BERKELEY, PROTECTED_NAME_BERKELEY
    elif dname == "german":
        return CAT_COLS_GERMAN, MIN_CLASS_SIZE_GERMAN, PROTECTED_NAME_GERMAN
    elif dname == "compas":
        return CAT_COLS_COMPAS, MIN_CLASS_SIZE_COMPAS, PROTECTED_NAME_COMPAS
    else:
        raise ValueError(f"Unknown dataset {dname}, please choose among adult, berkeley, german and compas")


