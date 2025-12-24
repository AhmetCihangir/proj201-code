import pandas as pd
from matplotlib import pyplot as plt
import numpy as np

from .constants_methods import base_dataset_dir
from .noaaPrecipitationData import NOAAPrecipitationData

class NOAAPrecipitationWithFertilizerInput(NOAAPrecipitationData):
    fertilizer_dataset : pd.DataFrame
    fertilizer_element_code : pd.DataFrame

    def __init__(self, precipitation_dataset : pd.DataFrame, fertilizer_dst : pd.DataFrame, ):
        super().__init__(precipitation_dataset)
        self.fertilizer_dataset = fertilizer_dst

        self.fertilizer_element_code = pd.read_csv(base_dataset_dir + "Inputs_FertilizersProduct_E_All_Data/Inputs_FertilizersProduct_E_ItemCodes.csv")

        self.handle_country_names()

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

    def handle_country_names(self):
        # different_country_names = list(set(self.dataset["Area"].unique()) ^ set(self.fertilizer_dataset["Area"].unique()))
        same_country_names = list(set(self.dataset["Area"].unique()) & set(self.fertilizer_dataset["Area"].unique()))

        fertilizer_countries = [
                                "Democratic Republic of the Congo", "Congo", "Democratic People's Republic of Korea", "Republic of Moldova",
                                "Saint Vincent and the Grenadines", "Venezuela (Bolivarian Republic of)",
                                "Viet Nam", "Republic of Korea", "Netherlands (Kingdom of the)", "Saint Lucia", "Russian Federation",
                                "United Republic of Tanzania", "Bolivia (Plurinational State of)", "Syrian Arab Republic",
                                "Saint Kitts and Nevis", "Iran (Islamic Republic of)", "China, Taiwan Province of", "China, mainland",
                                "United Kingdom of Great Britain and Northern Ireland", "United States of America", "Lao People's Democratic Republic",
                                ]
        precipitation_countries = [
            "DR Congo", "Congo Republic", "North Korea", "Moldova", "St. Vincent and the Grenadines",
            "Venezuela", "Vietnam", "South Korea", "Netherlands", "St. Lucia", "Russia", "Tanzania", "Bolivia", "Syria","St. Kitts and Nevis",
            "Iran", "Taiwan", "China", "United Kingdom", "United States", "Laos",
        ]


        country_map = dict(zip(fertilizer_countries, precipitation_countries))
        self.fertilizer_dataset["Area"] = self.fertilizer_dataset["Area"].replace(country_map)

        all_countries = list(set(same_country_names).union(set(fertilizer_countries).union(precipitation_countries)))

        self.dataset = self.dataset[self.dataset['Area'].isin(all_countries)]
        self.fertilizer_dataset = self.fertilizer_dataset[self.fertilizer_dataset['Area'].isin(all_countries)]

    def generate_each_year_total_precipitation_values(self, country_name : str, min_year : int = 1990, max_year : int = 2025) -> pd.DataFrame:
        total_precipitation_values_each_year = []

        # Area Code, Area, Year, Unit = mm/day, Total Precipitation

        for y in range(min_year, max_year + 1):
            total_precip = self.dataset[(self.dataset['Area'] == country_name) & (self.dataset["time"].dt.year == y)]["Summed Precipitation"].sum()

            total_precipitation_values_each_year.append({
                "Area Code" : self.fertilizer_dataset[self.fertilizer_dataset["Area"] == country_name]["Area Code"].iloc[0], "Area" : country_name,
                "Year": y, "Unit" : "mm/day","Total Precipitation": total_precip,
            })


        return pd.DataFrame(total_precipitation_values_each_year, index = None)

    def fit_plot_data_of_a_country_for_depending_on_one_fertilizer(self, country_name : str, num_ticks : int = 10, plot_type : str = "scatter", fertilizer_type : str = "", element_type : str = "Agricultural Use", models : list = [], year_min : int = 1990, year_max : int = 2023, scaling_factor_X : int = 10, scaling_factor_y : int = 100):
        if fertilizer_type is None or fertilizer_type == "":
            print("You need to specify fertilizer type.")
            return None

        if country_name is None or country_name == "":
            print("You need to specify Country Name.")
            return None


        relevant_fertilizer_dataset = self.fertilizer_dataset[(self.fertilizer_dataset["Item Code"] == self.turn_fertilizer_type_into_code(fertilizer_type)) & (self.fertilizer_dataset["Area"] == country_name) & (self.fertilizer_dataset["Element Code"] == self.turn_element_name_into_code(element_type))]
        relevant_fertilizer_dataset = self.generate_fertilizer_year_data(relevant_fertilizer_dataset)
        relevant_fertilizer_dataset = relevant_fertilizer_dataset[(relevant_fertilizer_dataset["Year"] >= year_min) & (relevant_fertilizer_dataset["Year"] <= year_max)]

        relevant_precipitation_dataset = self.generate_each_year_total_precipitation_values(country_name)
        relevant_precipitation_dataset = relevant_precipitation_dataset[(relevant_precipitation_dataset["Year"] >= year_min) & (relevant_precipitation_dataset["Year"] <= year_max)]

        # Fill Fertilizer Consumption Value with Total Values Over the 1990-2023 Years
        relevant_fertilizer_dataset["Value"] = relevant_fertilizer_dataset["Value"].fillna(0)

        relevant_precipitation_dataset = relevant_precipitation_dataset.drop(columns=["Area", "Area Code"], axis=1)
        relevant_fertilizer_dataset = relevant_fertilizer_dataset.sort_values(by="Year")

        relevant_data = pd.merge(relevant_precipitation_dataset, relevant_fertilizer_dataset, on="Year", how="inner").sort_values(by="Year")

        X = relevant_data["Value"].values

        # Scaling between 0 and 10
        X_norm = (X - X.min()) / (X.max() - X.min())
        X_scaled = X_norm * scaling_factor_X

        y_total = relevant_data["Total Precipitation"].values
        y_norm = (y_total - y_total.min()) / (y_total.max() - y_total.min())
        y_scaled = y_norm * scaling_factor_y

        selected_models = self.get_selected_models(models)
        model_key = f"{country_name} - Precipitation & Fertilizer - {fertilizer_type}"
        model_names = [mod.__name__ for mod in selected_models]

        for mod in selected_models:
            self.fitted_models.setdefault(model_key, {})


            if mod == self.fit_linear_function:
                model_dict = mod(X_scaled, y_scaled)
                self.fitted_models[model_key][mod.__name__] = model_dict
            else:
                model_dict = mod(X_scaled, y_scaled)
                self.fitted_models[model_key][mod.__name__] = model_dict

        fig, axes = plt.subplots(2,2, figsize=(16,12), facecolor='white')
        fig.patch.set_facecolor("white")
        num_ticks = scaling_factor_X + 1
        # Ploting Precipitation vs Fertilizer Usage with the given type

        axis1 = axes[0,0]

        self.plotter(X_scaled, y_scaled, axis=axis1, settings={
            "label":'Real Data', "color":'blue', "alpha" : 0.3, "title" : f"Precipitation vs {fertilizer_type} - Fertilizer in {country_name} between {year_min}-{year_max} - Fitted Models", "X_label" : f"{fertilizer_type} - {element_type}", "y_label" : "Precipitation Change - Total Value Each Year", "grid" : True, "rotation_X" : 45, "num_ticks" : num_ticks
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
            "isBarText" : True, "color" : "lightblue", "title" : f'R² Scores for {country_name} on Precipitation vs {fertilizer_type} Fertilizer - Fitted Models', "y_label" : 'R² Score', "rotation_X" : 45, "num_ticks" : num_ticks
        }, only_plot=False, plot_type="bar")

        # RMSE - Scores
        axis3 = axes[1, 0]
        rmse_results = [self.fitted_models[model_key][mod.__name__]['rmse'] for mod in selected_models]
        self.plotter(model_names, rmse_results, axis=axis3, settings={
            "isBarText" : True, "color" : "lightgreen", "title" : f'RMSE for {country_name} on Precipitation vs {fertilizer_type} Fertilizer - Fitted Models', "y_label" : 'RMSE', "rotation_X" : 45, "num_ticks" : num_ticks
        }, only_plot=False, plot_type="bar")

        # MAE - Scores

        axis4 = axes[1, 1]
        mae_results = [self.fitted_models[model_key][mod.__name__]['mae'] for mod in selected_models]
        self.plotter(model_names, mae_results, axis=axis4, settings={
            "isBarText" : True, "color" : "lightcoral", "title" : f'MAE for {country_name} on Precipitation vs {fertilizer_type} Fertilizer - Fitted Models', "y_label" : 'MAE', "rotation_X" : 45, "num_ticks" : num_ticks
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

