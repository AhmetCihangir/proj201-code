import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
from tqdm.notebook import tqdm
from sklearn.preprocessing import StandardScaler

from .faoDataset import FAODataset
from .constants_methods import handle_data

class FAOTemperatureDataset(FAODataset):    
    ELEMENT_CODE_TEMPERATURE_CHANGE = 7271
    fitted_models = {

    }

    def __init__(self, dataset):
        super().__init__(dataset[dataset['Element Code'] == self.ELEMENT_CODE_TEMPERATURE_CHANGE])

    def get_selected_models(self, model_names : list):
        model_functions = {
            "linear_function" : self.fit_linear_function,
            "exponential_function" : self.fit_exponential_function,
            "polynomial_2nd_degree_function" : self.fit_polynomial_2nd_degree_function,
            "polynomial_3rd_degree_function" : self.fit_polynomial_3rd_degree_function,
            "polynomial_4th_degree_function" : self.fit_polynomial_4th_degree_function,
            "logarithmic_function" : self.fit_logarithmic_function,
            "sigmoid_function" : self.fit_sigmoid_function,
            "trigonometric_sine_function" : self.trigonometric_sine_function,
            "trigonometric_cosine_function" : self.trigonometric_cosine_function,
        }
        return [model_functions[name] for name in model_names if name in model_functions]

    def change_month_values_to_yearly_values(self, dst : pd.DataFrame, min_year : int = 1961, max_year : int = 2024) -> pd.DataFrame:
        month_dataset = []


        for m in tqdm(["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], desc="Months"):
            rows = dst[(dst["Months"] == m)]

            for _, row in rows.iterrows():
                for year in range(min_year, max_year + 1):

                    new_row = {
                        'Area Code': row['Area Code'],
                        'Area': row['Area'],
                        'Element Code': row['Element Code'],
                        'Element': row['Element'],
                        'Unit': row['Unit'],
                        'Year': year,
                        'Value': row[f'Y{year}'],
                        'Months': row['Months'],
                        'Months Code': row['Months Code'],
                        "Year Month": f"{year}-{m}"
                    }
                    month_dataset.append(new_row)


        month_dataset = pd.DataFrame(month_dataset)
        return month_dataset


    def plot_data_of_a_country_for_each_month(self, country_code , num_ticks = 10, plot_type = 'line'):
        country_data = self.dataset[(self.dataset["Area Code"] == country_code)]
        country_data = self.change_month_values_to_yearly_values(country_data)

        year_min = country_data['Year'].min()
        year_max = country_data['Year'].max()

        # fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10))

        plt.xticks(rotation=45)
        plt.tick_params(axis='x', labelsize=4)
        plt.title(f'Temperature Change on Land of {country_data["Area"].iloc[0]} for {year_min}-{year_max}')
        plt.xlabel('Year-Month')
        plt.ylabel('Temperature Change (°C)')
        plt.grid(False)
        plt.legend()

        if plot_type == 'line':
            plt.plot(
                country_data['Year Month'],
                country_data['Value'], label=country_data["Area"].iloc[0]
            )
        elif plot_type == 'scatter':
            plt.scatter(
                country_data['Year Month'],
                country_data['Value'], label=country_data["Area"].iloc[0]
            )

        plt.show()

    def plot_data_of_a_country_for_a_month(self, country_code , num_ticks = 10, plot_type = 'line', month : str = 'January'):
        country_data = self.dataset[(self.dataset["Area Code"] == country_code) & (self.dataset["Months"] == month)]
        country_data = self.change_month_values_to_yearly_values(country_data)

        year_min = country_data['Year'].min()
        year_max = country_data['Year'].max()

        # fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10))

        plt.xticks(rotation=45)
        plt.tick_params(axis='x', labelsize=4)
        plt.title(f'Temperature Change on Land of {country_data["Area"].iloc[0]} for {year_min}-{year_max} - {month}')
        plt.xlabel('Year-Month')
        plt.ylabel('Temperature Change (°C)')
        plt.grid(False)
        plt.legend()

        if plot_type == 'line':
            plt.plot(
                country_data['Year Month'],
                country_data['Value'], label=country_data["Area"].iloc[0]
            )
        elif plot_type == 'scatter':
            plt.scatter(
                country_data['Year Month'],
                country_data['Value'], label=country_data["Area"].iloc[0]
            )

        plt.show()

    def fit_and_plot_for_a_country_a_month(self, country_code , month : str = 'January', models : list = []) -> None:
        country_data = self.dataset[(self.dataset["Area Code"] == country_code) & (self.dataset["Months"] == month)]
        country_data = self.change_month_values_to_yearly_values(country_data)

        selected_models = self.get_selected_models(models)

        X = country_data['Year'].values
        y = country_data['Value'].values

        X_norm = (X - X.min()) / (X.max() - X.min())
        X_scaled = X_norm * 10

        for mod in selected_models:
            self.fitted_models.setdefault(f"{country_data['Area'].iloc[0]}_{month}", {})


            if mod == self.fit_linear_function:
                model_dict = mod(X, y)
                self.fitted_models[f"{country_data['Area'].iloc[0]}_{month}"][mod.__name__] = model_dict
            else:
                model_dict = mod(X_scaled, y)
                self.fitted_models[f"{country_data['Area'].iloc[0]}_{month}"][mod.__name__] = model_dict

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        country_name = country_data['Area'].iloc[0]

        year_min = country_data['Year'].min()
        year_max = country_data['Year'].max()

        model_names = [mod.__name__ for mod in selected_models]


        axis1 = axes[0, 0]
        # alpha == !opacity
        axis1.scatter(X, y, label='Real Data', color='blue', alpha = 0.3, )

        for mod in selected_models:
            model_dict = self.fitted_models[f"{country_name}_{month}"][mod.__name__]
            axis1.plot(X, model_dict['preds'], label=f'{mod.__name__} Prediction', color=model_dict['color'], linestyle='--')

        axis1.set_title(f'Temperature Change on Land of {country_name} for {year_min}-{year_max} - {month} - Fitted Models')
        axis1.set_xlabel('Year')
        axis1.set_ylabel('Temperature Change (°C)')
        axis1.legend()
        axis1.grid(True, alpha=0.3)

        # R2 Scores Bar Plot

        axis2 = axes[0, 1]
        r2_results = [self.fitted_models[f"{country_name}_{month}"][mod.__name__]['r2'] for mod in selected_models]
        bars2 = axis2.bar(model_names, r2_results, color='lightblue')

        axis2.set_title(f'R² Scores for {country_name} - {month} - Fitted Models')
        axis2.set_ylabel('R² Score')
        axis2.set_xticklabels(model_names, rotation=45)

        for bar, r2 in zip(bars2, r2_results):
            axis2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{r2:.2f}', ha='center', va='bottom')

        # RMSE Bar Plot

        axis3 = axes[1, 0]
        rmse_results = [self.fitted_models[f"{country_name}_{month}"][mod.__name__]['rmse'] for mod in selected_models]

        bars3 = axis3.bar(model_names, rmse_results, color='lightgreen')

        axis3.set_title(f'RMSE for {country_name} - {month} - Fitted Models')
        axis3.set_ylabel('RMSE')
        axis3.set_xticklabels(model_names, rotation=45)

        for bar, rmse in zip(bars3, rmse_results):
            axis3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{rmse:.2f}', ha='center', va='bottom')

        # MAE Bar Plot

        axis4 = axes[1, 1]
        mae_results = [self.fitted_models[f"{country_name}_{month}"][mod.__name__]['mae'] for mod in selected_models]

        bars4 = axis4.bar(model_names, mae_results, color='lightcoral')

        axis4.set_title(f'MAE for {country_name} - {month} - Fitted Models')
        axis4.set_ylabel('MAE')
        axis4.set_xticklabels(model_names, rotation=45)

        for bar, mae in zip(bars4, mae_results):
            axis4.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{mae:.2f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.show()

    def fit_and_plot_for_a_country_mean_of_each_year(self, country_name : str, models : list = ["linear_function"]) -> None:
        country_code = self.turn_country_name_into_code(country_name)
        country_data = self.dataset[self.dataset["Area Code"] == country_code]
        country_data = self.change_month_values_to_yearly_values(country_data)

        country_data = handle_data(country_data)

        selected_models = self.get_selected_models(models)

        year_min = country_data['Year'].min()
        year_max = country_data['Year'].max()


        y_values = []

        for year in range(year_min, year_max + 1):
            y_values.append(country_data[(country_data['Year'] == year)]['Value'].mean())

        y = pd.Series(y_values)
        X = np.arange(year_min, year_max + 1)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X.reshape(-1, 1))

        for mod in selected_models:
            self.fitted_models.setdefault(f"{country_name}_All_Years", {})


            if mod == self.fit_linear_function:
                model_dict = mod(X_scaled, y)
                self.fitted_models[f"{country_name}_All_Years"][mod.__name__] = model_dict
            else:
                model_dict = mod(X_scaled, y)
                self.fitted_models[f"{country_name}_All_Years"][mod.__name__] = model_dict

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        model_names = [mod.__name__ for mod in selected_models]


        axis1 = axes[0, 0]
        # alpha == !opacity
        axis1.scatter(X, y, label='Real Data', color='blue', alpha = 0.3, )

        for mod in selected_models:
            model_dict = self.fitted_models[f"{country_name}_All_Years"][mod.__name__]
            axis1.plot(X, model_dict['preds'], label=f'{mod.__name__} Prediction', color=model_dict['color'], linestyle='--')

        axis1.set_title(f'Temperature Change on Land of {country_name} for {year_min}-{year_max} - Fitted Models')
        axis1.set_xlabel('Year')
        axis1.set_ylabel('Temperature Change (°C)')
        axis1.legend()
        axis1.grid(True, alpha=0.3)

        # R2 Scores Bar Plot

        axis2 = axes[0, 1]
        r2_results = [self.fitted_models[f"{country_name}_All_Years"][mod.__name__]['r2'] for mod in selected_models]
        bars2 = axis2.bar(model_names, r2_results, color='lightblue')

        axis2.set_title(f'R² Scores for {country_name}_All_Years - Fitted Models')
        axis2.set_ylabel('R² Score')
        axis2.set_xticklabels(model_names, rotation=45)

        for bar, r2 in zip(bars2, r2_results):
            axis2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{r2:.2f}', ha='center', va='bottom')

        # RMSE Bar Plot

        axis3 = axes[1, 0]
        rmse_results = [self.fitted_models[f"{country_name}_All_Years"][mod.__name__]['rmse'] for mod in selected_models]

        bars3 = axis3.bar(model_names, rmse_results, color='lightgreen')

        axis3.set_title(f'RMSE for {country_name}_All_Years - Fitted Models')
        axis3.set_ylabel('RMSE')
        axis3.set_xticklabels(model_names, rotation=45)

        for bar, rmse in zip(bars3, rmse_results):
            axis3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{rmse:.2f}', ha='center', va='bottom')

        # MAE Bar Plot

        axis4 = axes[1, 1]
        mae_results = [self.fitted_models[f"{country_name}_All_Years"][mod.__name__]['mae'] for mod in selected_models]

        bars4 = axis4.bar(model_names, mae_results, color='lightcoral')

        axis4.set_title(f'MAE for {country_name}_All_Years - Fitted Models')
        axis4.set_ylabel('MAE')
        axis4.set_xticklabels(model_names, rotation=45)

        for bar, mae in zip(bars4, mae_results):
            axis4.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{mae:.2f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.show()

    # Use K-means clustering to find clusters of countries depending on temperature change
    # The number of clusters will be calculated depending on the Elbow Method - WCSS
    # WCSS - The distance of center points to their closest data points

    def find_and_cluster_counties_depending_on_temperature_change(self, year_min : int = 1961, year_max : int = 2024, is_finding_best : bool = False, num_k : int = 3, num_tests : int = 10, max_iter : int = 300) -> dict:
        # TODO : Get Countries List

        country_list = pd.read_csv("./faodatas/Environment_Temperature_change_E_All_Data/Environment_Temperature_change_E_AreaCodes.csv")
        country_list = handle_data(country_list)

        yearly_country_values = self.change_month_values_to_yearly_values(self.dataset)
        yearly_country_values = yearly_country_values[(yearly_country_values["Year"] >= year_min) & (yearly_country_values["Year"] <= year_max)]
        yearly_country_values = handle_data(yearly_country_values)
        country_size = yearly_country_values["Area Code"].nunique()


        for country_code in tqdm(country_list["Area Code"], desc="Countries Nan"):
            if country_code not in yearly_country_values["Area Code"].values:
                country_list = country_list[country_list["Area Code"] != country_code]

        # TODO : Apply Mean of Each Years Temperature Change to Each Country

        all_mean_values_of_countries = []

        for i in tqdm(range(country_size), desc="Countries"):
            for y in range(year_min, year_max + 1):
                country_mean_year = yearly_country_values[(yearly_country_values["Area Code"] == country_list["Area Code"].iloc[i]) & (yearly_country_values["Year"] == y)]["Value"].mean()
                all_mean_values_of_countries.append({
                    "Area Code" : country_list["Area Code"].iloc[i],
                    "Area" : country_list["Area"].iloc[i],
                    "Year" : y,
                    "Mean" : country_mean_year,
                })

        all_mean_values_of_countries = pd.DataFrame(all_mean_values_of_countries, index=None)

        # all_mean_values_of_countries = handle_data(all_mean_values_of_countries)
        all_mean_values_of_countries = all_mean_values_of_countries.dropna(subset=['Mean'])


        # TODO : Fit linear_regression to each country to calculate the slope of the line

        all_fitted_countries = []


        for l in tqdm(range(country_size), desc="Fit Linear Regression"):
            country_data = all_mean_values_of_countries[(all_mean_values_of_countries["Area Code"] == country_list["Area Code"].iloc[l])]
            X = country_data["Year"].values
            y = country_data["Mean"].values

            fitted_model_dict = self.fit_linear_function(X, y)

            all_fitted_countries.append({
                "Area Code" : country_list["Area Code"].iloc[l],
                "Area" : country_list["Area"].iloc[l],
                "Coefficient" : fitted_model_dict["model"].coef_[0],
                "R2" : fitted_model_dict["r2"],
                "RMSE" : fitted_model_dict["rmse"],
                "MAE" : fitted_model_dict["mae"],
                "Intercept" : fitted_model_dict["model"].intercept_,
            })

        all_fitted_countries = pd.DataFrame(all_fitted_countries, index=None)

        # TODO : Construct K-Means Algorithm to cluster countries depending on the slope of the line
        from sklearn.cluster import KMeans

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(all_fitted_countries[["Coefficient"]])
        RANDOM_STATE = 42

        if is_finding_best:
            wcss = []

            for i in tqdm(range(1, num_tests), desc="WCSS"):
                kmeans = KMeans(n_clusters=i, init='k-means++', random_state=RANDOM_STATE, max_iter=max_iter)
                kmeans.fit(X_scaled)
                wcss.append(kmeans.inertia_)

            plt.figure(figsize=(8, 5))
            plt.plot(range(1, num_tests), wcss, marker='o', linestyle='--')
            plt.title('Elbow Method for Optimal K - Temperature (Clustering on Coefficients)')
            plt.xlabel('Number of Clusters (K)')
            plt.ylabel('WCSS (Inertia)')
            plt.grid(True)
            plt.show()

            return {
                "wcss" : wcss,
            }

        else:
            kmeans = KMeans(n_clusters=num_k, init='k-means++', random_state=RANDOM_STATE, max_iter=max_iter)
            kmeans.fit(X_scaled)

            preds = kmeans.predict(X_scaled)

            all_fitted_countries["Cluster"] = preds

            cluster_avg_coefs = []
            for cls in range(num_k):
                cluster_countries = all_fitted_countries[all_fitted_countries["Cluster"] == cls]
                avg_coef = cluster_countries["Coefficient"].mean()
                cluster_avg_coefs.append((cls, avg_coef))

            cluster_avg_coefs.sort(key=lambda x: x[1])
            cluster_to_severity = {cluster_id: idx for idx, (cluster_id, _) in enumerate(cluster_avg_coefs)}
            all_fitted_countries["Severity"] = all_fitted_countries["Cluster"].map(cluster_to_severity)

            if num_k == 3:
                severity_names = {
                    0: "Low Temperature Impact",
                    1: "Moderate Temperature Impact",
                    2: "High Temperature Impact"
                }
            elif num_k == 2:
                severity_names = {
                    0: "Low Temperature Impact",
                    1: "High Temperature Impact"
                }
            elif num_k == 4:
                severity_names = {
                    0: "Minimal Temperature Impact",
                    1: "Low Temperature Impact",
                    2: "Moderate Temperature Impact",
                    3: "Severe Temperature Impact"
                }
            elif num_k == 5:
                severity_names = {
                    0: "Minimal Temperature Impact",
                    1: "Low Temperature Impact",
                    2: "Moderate Temperature Impact",
                    3: "High Temperature Impact",
                    4: "Severe Temperature Impact"
                }
            else:
                severity_names = {i: f"Impact Level {i+1}" for i in range(num_k)}
            
            all_fitted_countries["Severity_Name"] = all_fitted_countries["Severity"].map(severity_names)

            plt.figure(figsize=(10, 6))

            scatter = plt.scatter(
                x=all_fitted_countries.index, # Use the index for the x-axis or just a dummy series
                y=all_fitted_countries['Coefficient'],
                c=all_fitted_countries['Severity'],
                cmap='RdYlGn_r',
                s=150,
                alpha=0.8,
                edgecolors='k'
            )

            

            # # Optional: Add Area labels
            # for i, row in all_fitted_countries.iterrows():
            #     plt.annotate(row['Area'], (i, row['Coefficient']), textcoords="offset points", xytext=(0,10), ha='center', fontsize=8)

            plt.title('Areas Clustered by Linear Regression Slope (Coefficient)')
            plt.xlabel('Data Point Index (Area)')
            plt.ylabel('Coefficient Value (Slope)')
            plt.grid(axis='y', linestyle='--')

            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor=plt.cm.RdYlGn_r(i/(num_k-1)), 
                                 edgecolor='k', 
                                 label=severity_names[i]) 
                          for i in range(num_k)
            ]


            plt.legend(handles=legend_elements, title="Severity Levels", bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.show()

            return_dict = {}

            for severity_level in range(num_k):
                severity_name = severity_names[severity_level]
                countries = all_fitted_countries[all_fitted_countries["Severity"] == severity_level]["Area"].values
                return_dict[severity_name] = countries

            return return_dict

