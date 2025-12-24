import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from matplotlib import pyplot as plt
import numpy as np

from .constants_methods import colors

import warnings
warnings.filterwarnings("ignore")

class FAODataset:
    dataset : pd.DataFrame

    @staticmethod
    def linear_function(x, y) -> LinearRegression:
        model = LinearRegression()
        model.fit(x.reshape(-1, 1), y)
        return model
    
    @staticmethod 
    def fit_linear_function(X, y) -> dict:
        model = FAODataset.linear_function(X, y)
        y_pred = model.predict(X.reshape(-1, 1))
        r2 = r2_score(y, y_pred)
        rmse = mean_squared_error(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        return {
            "model" : model,
            "r2" : r2,
            "rmse" : rmse,
            "mae" : mae,
            "preds" : y_pred,
            "color" : "teal"
        }


    @staticmethod 
    def exponential_function(x, a, b, c):
        return a * np.exp(b * x) + c
    
    @staticmethod
    def fit_exponential_function(X, y) -> dict:
        try:
            params, covariance = curve_fit(FAODataset.exponential_function, X, y, maxfev=5000)
            y_pred = FAODataset.exponential_function(X, *params)
            r2 = r2_score(y, y_pred)
            rmse = mean_squared_error(y, y_pred)
            mae = mean_absolute_error(y, y_pred)
            return {
                "params" : params,
                "covariance" : covariance,
                "r2" : r2,
                "rmse" : rmse,
                "mae" : mae,
                "preds" : y_pred,
                "color" : "orange"
            }
        except Exception as e:
            print("Error occurred while fitting exponential function:", e)
            return {"error": str(e)}

    @staticmethod
    def polynomial_2nd_degree_function(x, a, b, c):
        return a * x**2 + b * x + c

    @staticmethod
    def fit_polynomial_2nd_degree_function(X, y) -> dict:
        try:
            params, covariance = curve_fit(FAODataset.polynomial_2nd_degree_function, X, y, maxfev=5000)
            y_pred = FAODataset.polynomial_2nd_degree_function(X, *params)
            r2 = r2_score(y, y_pred)
            rmse = mean_squared_error(y, y_pred)
            mae = mean_absolute_error(y, y_pred)
            return {
                "params" : params,
                "covariance" : covariance,
                "r2" : r2,
                "rmse" : rmse,
                "mae" : mae,
                "preds" : y_pred,
                "color" : "green",
            }
        except Exception as e:
            print("Error occurred while fitting polynomial 2nd degree function:", e)
            return {"error": str(e)}


    @staticmethod
    def polynomial_3rd_degree_function(x, a, b, c, d):
        return a * x**3 + b * x**2 + c * x + d
    
    @staticmethod
    def fit_polynomial_3rd_degree_function(X, y) -> dict:
        try:
            params, covariance = curve_fit(FAODataset.polynomial_3rd_degree_function, X, y, maxfev=5000)
            y_pred = FAODataset.polynomial_3rd_degree_function(X, *params)
            r2 = r2_score(y, y_pred)
            rmse = mean_squared_error(y, y_pred)
            mae = mean_absolute_error(y, y_pred)
            return {
                "params" : params,
                "covariance" : covariance,
                "r2" : r2,
                "rmse" : rmse,
                "mae" : mae,
                "preds" : y_pred,
                "color" : "red"
            }
        except Exception as e:
            print("Error occurred while fitting polynomial 3rd degree function:", e)
            return {"error": str(e)}
        
    @staticmethod
    def polynomial_4th_degree_function(x, a, b, c, d, e):
        return a * x**4 + b * x**3 + c * x**2 + d * x + e
    
    @staticmethod
    def fit_polynomial_4th_degree_function(X, y) -> dict:
        try:
            params, covariance = curve_fit(FAODataset.polynomial_4th_degree_function, X, y, maxfev=5000)
            y_pred = FAODataset.polynomial_4th_degree_function(X, *params)
            r2 = r2_score(y, y_pred)
            rmse = mean_squared_error(y, y_pred)
            mae = mean_absolute_error(y, y_pred)
            return {
                "params" : params,
                "covariance" : covariance,
                "r2" : r2,
                "rmse" : rmse,
                "mae" : mae,
                "preds" : y_pred,
                "color" : "aqua",
            }
        except Exception as e:
            print("Error occurred while fitting polynomial 4th degree function:", e)
            return {"error": str(e)}

    @staticmethod
    def logarithmic_function(x, a, b):
        return a * np.log(x) + b
    
    @staticmethod
    def fit_logarithmic_function(X, y) -> dict:
        try:

            params, covariance = curve_fit(FAODataset.logarithmic_function, X, y, maxfev=5000)
            y_pred = FAODataset.logarithmic_function(X, *params)
            r2 = r2_score(y, y_pred)
            rmse = mean_squared_error(y, y_pred)
            mae = mean_absolute_error(y, y_pred)
            return {
                "params" : params,
                "covariance" : covariance,
                "r2" : r2,
                "rmse" : rmse,
                "mae" : mae,
                "preds" : y_pred,
                "color" : "darkviolet",
            }
        except Exception as e:
            print("Error occurred while fitting logarithmic function:", e)
            return {"error": str(e)}


    @staticmethod
    def sigmoid_function(x, a, b):
        return 1 / (1 + np.exp(-a * (x - b)))

    @staticmethod
    def fit_sigmoid_function(X, y) -> dict:
        try:
            params, covariance = curve_fit(FAODataset.sigmoid_function, X, y, maxfev=5000)
            y_pred = FAODataset.sigmoid_function(X, *params)
            r2 = r2_score(y, y_pred)
            rmse = mean_squared_error(y, y_pred)
            mae = mean_absolute_error(y, y_pred)
            return {
                "params" : params,
                "covariance" : covariance,
                "r2" : r2,
                "rmse" : rmse,
                "mae" : mae,
                "preds" : y_pred,
            }
        except Exception as e:
            print("Error occurred while fitting sigmoid function:", e)
            return {"error": str(e)}

    @staticmethod
    def trigonometric_sine_function(x, a, b, c):
        return a * np.sin(b * x + c)

    @staticmethod
    def trigonometric_cosine_function(x, a, b, c):
        return a * np.cos(b * x + c)

    def __init__(self, dataset):
        self.dataset = dataset

    def create_ticks(self, steps, start, end):
        x_interval = np.arange(start, end + 1, steps, dtype=int)

        if start not in x_interval:
            x_interval = np.insert(x_interval, 0, start)

        if end not in x_interval:
            x_interval = np.append(x_interval, end)

        return x_interval

    def plot_data_of_a_country(self, country_name : str, num_ticks: int = 10, n_rows : int = 2, n_cols : int = 2, plot_type : str = 'line'):
        # n_items = self.dataset["Item"].nunique()
        
        # if(n_items > 1):
        #     n_rows = n_items * n_rows

        country_data = self.dataset[self.dataset["Area"] == country_name]

        year_min = country_data['Year'].min()
        year_max = country_data['Year'].max()

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10))

        num_data = country_data['Element'].nunique()
        index_data = 0 
        for r in range(n_rows):
            for c in range(n_cols):
                if(index_data < num_data):
                    if n_rows == 1 or n_cols == 1:
                        graph = axes[c if n_rows == 1 else r]
                    else:
                        graph = axes[r, c]

                    graph.set_xticks(self.create_ticks(num_ticks, year_min, year_max))
                    graph.tick_params(axis='x', labelsize=6)
                    graph.legend()
                    graph.set_xlabel('Year')

                    graph.set_title(f"{country_data['Element'].unique()[index_data].capitalize()} of {country_name}")
                    graph.set_ylabel(country_data[country_data["Element"] == country_data['Element'].unique()[index_data]]["Unit"].iloc[0])
                    if(plot_type == 'line'):
                        graph.plot(country_data[country_data["Element"] == country_data['Element'].unique()[index_data]]['Year'], 
                                   country_data[country_data["Element"] == country_data['Element'].unique()[index_data]]['Value'], label=country_name)
                    elif(plot_type == 'scatter'):
                        graph.scatter(country_data[country_data["Element"] == country_data['Element'].unique()[index_data]]['Year'], 
                                   country_data[country_data["Element"] == country_data['Element'].unique()[index_data]]['Value'], label=country_name)
                    

                    index_data += 1


        plt.tight_layout()
        plt.show()
    
    def plot_data_of_all_countries(self, num_ticks: int = 10, n_rows : int = 3, n_cols : int = 1, plot_type : str = 'line'):
        n_items = self.dataset["Item"].nunique()
        
        if(n_items > 1):
            n_rows = n_items * n_rows

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))

        countries = self.dataset['Area'].unique()
        year_min = self.dataset['Year'].min()
        year_max = self.dataset['Year'].max()
        elements = self.dataset['Element'].unique()



        index_element = 0
        index_item = 0
        for r in range(n_rows):
            for c in range(n_cols):
                if(index_element < len(elements)):
                    if n_rows == 1 or n_cols == 1:
                        graph = axes[c if n_rows == 1 else r]
                    else:
                        graph = axes[r, c]
                    for i, country_name in enumerate(countries):
                        country_data = self.dataset[(self.dataset["Area"] == country_name) & (self.dataset["Element"] == elements[index_element]) & (self.dataset["Item"] == self.dataset['Item'].unique()[index_item]) ]
                        if(plot_type == 'line'):
                            graph.plot(country_data['Year'], 
                                    country_data['Value'], label=country_name, color=colors[i % len(colors)])
                        elif(plot_type == 'scatter'):
                            graph.scatter(country_data['Year'], 
                                    country_data['Value'], label=country_name, color=colors[i % len(colors)])

                    graph.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                    graph.set_xticks(self.create_ticks(num_ticks, year_min, year_max))
                    graph.tick_params(axis='x', labelsize=6)
                    graph.set_xlabel('Year')
                    graph.set_title(f"{self.dataset['Item'].unique()[index_item]} {elements[index_element].capitalize()} of all countries")
                    graph.set_ylabel(self.dataset[self.dataset["Element"] == elements[index_element]]["Unit"].iloc[0])

                    index_element += 1
            
            if((r+1) % len(elements) == 0):
                index_item += 1
                index_element = 0
            

        plt.tight_layout()
        plt.show()

    def get_number_of_elements(self) -> int:
        return self.dataset['Element'].nunique()

    def turn_country_name_into_code(self, country_name : str) -> int:
        country_dataset = pd.read_csv("faodatas/Inputs_FertilizersProduct_E_All_Data/Inputs_FertilizersProduct_E_AreaCodes.csv")
        if country_name in country_dataset["Area"].values:
            return country_dataset[country_dataset["Area"] == country_name]["Area Code"].iloc[0]
        else:
            return -1

    def turn_country_code_into_name(self, country_code : int) -> str:
        country_dataset = pd.read_csv("faodatas/Inputs_FertilizersProduct_E_All_Data/Inputs_FertilizersProduct_E_AreaCodes.csv")
        if country_code in country_dataset["Area Code"].values():
            return country_dataset[country_dataset["Area Code"] == country_code]["Area"].iloc[0]
        else:
            return ""
