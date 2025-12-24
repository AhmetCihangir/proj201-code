import pandas as pd
from matplotlib import pyplot as plt
import numpy as np

from .constants_methods import base_dataset_dir
from .faoTemperatureDataset import FAOTemperatureDataset

class FAODatasetTemperatureWithFertilizerInput(FAOTemperatureDataset):
    fertilizer_dataset : pd.DataFrame
    fertilizer_element_code : pd.DataFrame

    def __init__(self, temperature_dataset, fertilizer_dst : pd.DataFrame, ):
        super().__init__(temperature_dataset)
        self.fertilizer_dataset = fertilizer_dst

        self.fertilizer_element_code = pd.read_csv(base_dataset_dir + "Inputs_FertilizersProduct_E_All_Data/Inputs_FertilizersProduct_E_ItemCodes.csv")

    def turn_element_name_into_code(self, element_name : str) -> int:
        if element_name in self.fertilizer_dataset["Element"].values:
            return self.fertilizer_dataset[self.fertilizer_dataset["Element"] == element_name]["Element Code"].iloc[0]
        else:
            return -1

    def turn_fertilizer_type_into_code(self, fertilizer_type : str):
        if fertilizer_type != "":
            return self.fertilizer_element_code[self.fertilizer_element_code["Item"] == fertilizer_type]["Item Code"].iloc[0]

    def generate_fertilizer_year_data(self, data : pd.DataFrame, min_year : int = 1990, max_year : int = 2023) -> pd.DataFrame:
        if data is not None:
            year_dataset = []

            for _, row in data.iterrows():
                for year in range(min_year, max_year + 1):
                    new_row = {
                        "Area Code" : row["Area Code"],
                        'Area': row['Area'],
                        'Item Code': row['Item Code'],
                        'Item': row['Item'],
                        'Element Code': row['Element Code'],
                        'Element': row['Element'],
                        'Unit': row['Unit'],
                        'Year': year,
                        'Value': row[f'Y{year}'],
                    }
                    year_dataset.append(new_row)
            return pd.DataFrame(year_dataset)
        else:
            return pd.DataFrame([])

    def mean_median_values_of_each_year_temperature_change(self, year : int, country_name : str = "", fill_na_with_mean : bool = False) -> pd.DataFrame:
        if country_name is None or country_name == "":
            print("You need to specify Country Name.")
  
        relevant_data = self.dataset[(self.dataset["Year"] == year) & (self.dataset["Area Code"] == self.turn_country_name_into_code(country_name))]


        if fill_na_with_mean:
            relevant_data["Value"] = relevant_data["Value"].fillna(relevant_data["Value"].mean())
        else:
            relevant_data["Value"] = relevant_data["Value"].fillna(0.0)

        mean_value = relevant_data["Value"].mean()
        median_value = relevant_data["Value"].median()
        new_row = relevant_data.drop(["Months", "Months Code", "Year Month", "Value"], axis=1).iloc[0]

        new_row["Median"] = median_value
        new_row["Mean"] = mean_value

        return new_row

    def generate_each_year_mean_and_median_temperature_values(self, country_name : str = "", min_year : int = 1990, max_year : int = 2023) -> pd.DataFrame:
        mean_median_dataset = pd.DataFrame([], columns=["Area Code","Area","Element Code","Element","Unit","Year","Value","Median","Mean"])

        for y in range(min_year, max_year + 1):
            new_row = self.mean_median_values_of_each_year_temperature_change(y, country_name)

            mean_median_dataset = pd.concat([mean_median_dataset, pd.DataFrame([new_row])], ignore_index=True)

        return mean_median_dataset


    def fit_plot_data_of_a_country_for_depending_on_one_fertilizer(self, country_name : str, num_ticks : int = 10, plot_type : str = "scatter", fertilizer_type : str = "", element_type : str = "Agricultural Use", models : list = [], year_min : int = 1990, year_max : int = 2023, scaling_factor_X : int = 10):
        if fertilizer_type is None or fertilizer_type == "":
            print("You need to specify fertilizer type.")
            return None

        if country_name is None or country_name == "":
            print("You need to specify Country Name.")
            return None


        relevant_fertilizer_dataset = self.fertilizer_dataset[(self.fertilizer_dataset["Item Code"] == self.turn_fertilizer_type_into_code(fertilizer_type)) & (self.fertilizer_dataset["Area Code"] == self.turn_country_name_into_code(country_name)) & (self.fertilizer_dataset["Element Code"] == self.turn_element_name_into_code(element_type))]

        relevant_fertilizer_dataset = self.generate_fertilizer_year_data(relevant_fertilizer_dataset)
        relevant_fertilizer_dataset = relevant_fertilizer_dataset[(relevant_fertilizer_dataset["Year"] >= year_min) & (relevant_fertilizer_dataset["Year"] <= year_max)]

        self.dataset = self.change_month_values_to_yearly_values(self.dataset)
        relevant_temperature_dataset = self.generate_each_year_mean_and_median_temperature_values(country_name)
        relevant_temperature_dataset = relevant_temperature_dataset[(relevant_temperature_dataset["Year"] >= year_min) & (relevant_temperature_dataset["Year"] <= year_max)]

        # Fill Fertilizer Consumption Value with Mean Values Over the 1990-2023 Years
        relevant_fertilizer_dataset["Value"] = relevant_fertilizer_dataset["Value"].fillna(0)

        relevant_temperature_dataset = relevant_temperature_dataset.drop(columns=["Area", "Area Code", "Value"], axis=1)
        relevant_fertilizer_dataset = relevant_fertilizer_dataset.sort_values(by="Year")

        relevant_data = pd.merge(relevant_temperature_dataset, relevant_fertilizer_dataset, on="Year", how="inner").sort_values(by="Year")

        X = relevant_data["Value"].values

        # Scaling between 0 and 10
        X_norm = (X - X.min()) / (X.max() - X.min())
        X_scaled = X_norm * scaling_factor_X

        y_mean = relevant_data["Mean"].values
        y_median = relevant_data["Median"].values


        selected_models = self.get_selected_models(models)
        model_key = f"{country_name} - Temperature & Fertilizer - {fertilizer_type}"
        model_names = [mod.__name__ for mod in selected_models]

        for mod in selected_models:
            self.fitted_models.setdefault(model_key, {})


            if mod == self.fit_linear_function:
                model_dict = mod(X_scaled, y_mean)
                self.fitted_models[model_key][mod.__name__] = model_dict
            else:
                model_dict = mod(X_scaled, y_mean)
                self.fitted_models[model_key][mod.__name__] = model_dict

        fig, axes = plt.subplots(2,2, figsize=(16,12), facecolor='white')
        fig.patch.set_facecolor("white")
        num_ticks = scaling_factor_X + 1
        # Ploting Temperature vs Fertilizer Usage with the given type

        axis1 = axes[0,0]

        self.plotter(X_scaled, y_mean, axis=axis1, settings={
            "label":'Real Data', "color":'blue', "alpha" : 0.3, "title" : f"Temperature vs {fertilizer_type} - Fertilizer in {country_name} between {year_min}-{year_max} - Fitted Models", "X_label" : f"{fertilizer_type} - {element_type}", "y_label" : "Temperature Change - Mean Value Each Year", "grid" : True, "rotation_X" : 45, "num_ticks" : num_ticks
        },normalize_X=True, only_plot=False)

        for mod in selected_models:
            model_dict = self.fitted_models[model_key][mod.__name__]
            self.plotter(X, model_dict["preds"], axis=axis1, settings={
                "label" : f"{mod.__name__} Prediction", "color" : model_dict["color"], "linestyle" : "--", "rotation_X":45, "num_ticks" : num_ticks
            }, plot_type="line", normalize_X=True)

        axis1.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize='x-small')

        # R2 - Scores
        axis2 = axes[0, 1]
        r2_results = [self.fitted_models[model_key][mod.__name__]['r2'] for mod in selected_models]
        self.plotter(model_names, r2_results, axis=axis2, settings={
            "isBarText" : True, "color" : "lightblue", "title" : f'R² Scores for {country_name} on Temperature vs {fertilizer_type} Fertilizer - Fitted Models', "y_label" : 'R² Score', "rotation_X" : 45, "num_ticks" : num_ticks
        }, only_plot=False, plot_type="bar")

        # RMSE - Scores
        axis3 = axes[1, 0]
        rmse_results = [self.fitted_models[model_key][mod.__name__]['rmse'] for mod in selected_models]
        self.plotter(model_names, rmse_results, axis=axis3, settings={
            "isBarText" : True, "color" : "lightgreen", "title" : f'RMSE for {country_name} on Temperature vs {fertilizer_type} Fertilizer - Fitted Models', "y_label" : 'RMSE', "rotation_X" : 45, "num_ticks" : num_ticks
        }, only_plot=False, plot_type="bar")

        # MAE - Scores

        axis4 = axes[1, 1]
        mae_results = [self.fitted_models[model_key][mod.__name__]['mae'] for mod in selected_models]
        self.plotter(model_names, mae_results, axis=axis4, settings={
            "isBarText" : True, "color" : "lightcoral", "title" : f'MAE for {country_name} on Temperature vs {fertilizer_type} Fertilizer - Fitted Models', "y_label" : 'MAE', "rotation_X" : 45, "num_ticks" : num_ticks
        }, only_plot=False, plot_type="bar")

        plt.tight_layout()
        plt.show()


        return None



    def plotter(self, X, y, axis, settings : dict, normalize_X : bool = False, scaling_factor_X : int = 10, only_plot : bool = True, plot_type : str = "scatter"):
        """
        X: X - values
        y: y - values
        axis: Axis for plotting
        settings: Plot settings - {num_ticks, title, alpha, label, color, X_label, y_label, grid, rotation_X, isLegend, linestyle, isBarText}
        normalize_X: Normalizing X or not
        scaling_factor_X: Scaling factor of X

        """
        X_norm = (X - X.min()) / (X.max() - X.min()) if normalize_X else 0

        # Scaling between 0 and 10
        X_scaled = X_norm * scaling_factor_X

        if not only_plot:
            axis.set_title(settings.get("title"))
            axis.set_xlabel(settings.get("X_label"))
            axis.set_ylabel(settings.get("y_label"))
            axis.grid(settings.get("grid"), alpha=settings.get("alpha"))

            if type(X[0]) == np.float64:
                x_data = X_scaled if normalize_X else X
                # axis.set_xticks(x_data)
                # axis.set_xticklabels([f"{val:.2f}" for val in x_data], rotation=settings.get("rotation_X"))

                axis.set_xticks(
                    np.linspace(X_scaled.min(), X_scaled.max(), num=settings.get("num_ticks"))
                )
            else:
                axis.set_xticklabels(X_scaled if normalize_X else X, rotation=settings.get("rotation_X"))

            if settings.get("isLegend"):
                axis.legend(
                    bbox_to_anchor=settings.get("legend_bbox_to_anchor"), loc=settings.get("legend_loc"), fontsize=settings.get("legend_font_size")
                )

        if plot_type == "scatter":
            axis.scatter(X_scaled if normalize_X else X, y, label=settings.get("label"), color=settings.get("color"), alpha=settings.get("alpha"), )
        elif plot_type == "line" :
            axis.plot(X_scaled if normalize_X else X, y, label=settings.get("label"), color=settings.get("color"), linestyle=settings.get("linestyle"))
        elif plot_type == "bar":
            bars = axis.bar(X_scaled if normalize_X else X, y, color=settings.get("color"))
            if settings.get("isBarText"):
                for b, y_each in zip(bars, y):
                    axis.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{y_each:.2f}', ha='center', va='bottom')

        return axis

