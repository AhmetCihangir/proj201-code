import pandas as pd

colors = ["blue"]

base_dataset_dir = './faodatas/'

def handle_data(data : pd.DataFrame) -> pd.DataFrame:
    drop_countries = ["Falkland Islands (Malvinas)", "Central Asia", "Micronesia (Federated States of)", "Yemen", "Yugoslav SFR", "USSR", "Turks and Caicos Islands", "Tokelau", "Serbia and Montenegro", "Rwanda", "Réunion", "Sudan", "Sudan (former)", "South Sudan", "Belgium-Luxembourg","Ethiopia PDR", "Czechoslovakia"]
    
    data = data[~data['Area'].isin(drop_countries)]
    data = data.dropna()


    return data

