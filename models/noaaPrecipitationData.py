import geopandas as gpd
import geodatasets
from shapely.geometry import Point
import reverse_geocoder as rg
import country_converter as coco

import pandas as pd
from matplotlib import pyplot as plt
from tqdm.notebook import tqdm

from .faoDataset import FAODataset

class NOAAPrecipitationData(FAODataset):
    summed_precipitation_data : pd.DataFrame
    fitted_models : dict = {}
    fertilizer_dataset : pd.DataFrame

    def __init__(self, dst : pd.DataFrame) -> None:
        super().__init__(dst)

        self.dataset["time"] = pd.to_datetime(self.dataset["time"])
        # To turn 0-360 scale to -180-180 scale
        # self.dataset["lon"] = self.dataset["lon"].apply(lambda x: x - 360 if x > 180 else x)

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

    def match_each_country_with_its_coordinates(self) -> None:

        coordinates = list(zip(self.dataset["lat"], self.dataset["lon"]))
        results = rg.search(coordinates)
        self.dataset["Area ID"] = [x["cc"] for x in results]

        id_list = self.dataset["Area ID"].unique()
        name_list = coco.convert(id_list, to="name")
        id_name_list = list(zip(id_list, name_list))

        for id, name in tqdm(id_name_list, desc="Turn ID to Name"):
            self.dataset.loc[self.dataset["Area ID"] == id, "Area"] = name

        return None

    def sum_each_coordinates_precipitation(self) -> None:
        self.summed_precipitation_data = self.dataset.groupby(["Area", "time"])["precip"].sum().reset_index()

        self.summed_precipitation_data.rename(columns={"precip" : "Summed Precipitation"}, inplace=True)
        self.summed_precipitation_data.to_csv("PrecipitationData/summed_precipitation_data.csv", index=False)

    def find_and_cluster_countries_depending_on_precipitation_change(self, year_min : int = 1979, year_max : int = 2025, is_finding_best : bool = False, num_k : int = 3, num_tests : int = 10, max_iter : int = 300) -> dict:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        # TODO : Get Countries List

        country_list = self.dataset["Area"].unique()
        country_size = self.dataset["Area"].nunique()

        # TODO : Apply Mean of Each Years Precipitation Change to Each Country

        all_mean_values_of_countries = []

        for i in tqdm(range(country_size), desc="Countries"):
            for y in range(year_min, year_max + 1):
                country_data = self.dataset[(self.dataset["Area"] == country_list[i]) & (self.dataset["time"].dt.year == y)]


                all_mean_values_of_countries.append({
                    "Area" : country_list[i],
                    "Year" : y,
                    "Total" : country_data["Summed Precipitation"].sum(),
                })

        all_mean_values_of_countries = pd.DataFrame(all_mean_values_of_countries, index=None)



        # TODO : Fit linear_regression to each country to calculate the slope of the line

        all_fitted_countries = []


        for l in tqdm(range(country_size), desc="Fit Linear Regression"):
            country_data = all_mean_values_of_countries[(all_mean_values_of_countries["Area"] == country_list[l])]
            X = country_data["Year"].values.reshape(-1, 1)
            y = country_data["Total"].values.reshape(-1, 1)

            X_scaler = StandardScaler()
            y_scaler = StandardScaler()

            X_scaled = X_scaler.fit_transform(X)
            y_scaled = y_scaler.fit_transform(y)


            fitted_model_dict = self.fit_linear_function(X_scaled, y_scaled)

            all_fitted_countries.append({
                "Area" : country_list[l],
                "Coefficient" : fitted_model_dict["model"].coef_[0],
                "R2" : fitted_model_dict["r2"],
                "RMSE" : fitted_model_dict["rmse"],
                "MAE" : fitted_model_dict["mae"],
                "Intercept" : fitted_model_dict["model"].intercept_,
            })

        all_fitted_countries = pd.DataFrame(all_fitted_countries, index=None)

        # TODO : Construct K-Means Algorithm to cluster countries depending on the slope of the line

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
            plt.title('Elbow Method for Optimal K - Precipitation (Clustering on Coefficients)')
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
            
            # Calculate average coefficient for each cluster to order them
            cluster_avg_coefs = []
            for cls in range(num_k):
                cluster_countries = all_fitted_countries[all_fitted_countries["Cluster"] == cls]
                avg_coef = cluster_countries["Coefficient"].mean()
                cluster_avg_coefs.append((cls, avg_coef))

            # Sort clusters by average coefficient (ascending = least to most affected)
            cluster_avg_coefs.sort(key=lambda x: x[1])                
            
            # Create mapping from original cluster ID to severity level
            cluster_to_severity = {cluster_id: idx for idx, (cluster_id, _) in enumerate(cluster_avg_coefs)}

            # Create severity names
            if num_k == 3:
                severity_names = {
                    0: "Decreased Precipitation (Drought Risk)",
                    1: "Stable Precipitation",
                    2: "Increased Precipitation (Flood Risk)"
                }
            elif num_k == 2:
                severity_names = {
                    0: "Decreased Precipitation",
                    1: "Increased Precipitation"
                }
            elif num_k == 4:
                severity_names = {
                    0: "High Decrease (Severe Drought Risk)",
                    1: "Moderate Decrease",
                    2: "Stable/Slight Increase",
                    3: "High Increase (Flood Risk)"
                }
            elif num_k == 5:
                severity_names = {
                    0: "Severe Decrease (Extreme Drought)",
                    1: "Moderate Decrease",
                    2: "Stable Precipitation",
                    3: "Moderate Increase",
                    4: "High Increase (Extreme Flood Risk)"
                }
            else:
                severity_names = {i: f"Precipitation Level {i+1}" for i in range(num_k)}

            # Map clusters to named severity levels
            all_fitted_countries["Severity"] = all_fitted_countries["Cluster"].map(cluster_to_severity)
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
            plt.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='No Change')
            plt.grid(axis='y', linestyle='--')

            from matplotlib.patches import Patch

            legend_elements = [Patch(facecolor=plt.cm.RdYlGn_r(i/(num_k-1)), 
                                    edgecolor='k', 
                                    label=severity_names[i]) 
                            for i in range(num_k)]
            plt.legend(handles=legend_elements, title="Variability Level",
                    loc='upper left', fontsize=10, bbox_to_anchor=(1.05, 1))

            plt.show()

            return_dict = {}

            for severity_level in range(num_k):
                severity_name = severity_names[severity_level]
                countries = all_fitted_countries[all_fitted_countries["Severity"] == severity_level]["Area"].values
                return_dict[severity_name] = countries

            return return_dict



