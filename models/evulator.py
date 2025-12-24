import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from xgboost import plot_importance
from tqdm.notebook import tqdm


from .faoDatasetTemperatureWithFertilizerInput import FAODatasetTemperatureWithFertilizerInput
from .noaaPrecipitationWithFertilizerInput import NOAAPrecipitationWithFertilizerInput

class Evaluator:
    temperature: FAODatasetTemperatureWithFertilizerInput
    precipitation: NOAAPrecipitationWithFertilizerInput

    def __init__(
        self,
        temperature: FAODatasetTemperatureWithFertilizerInput,
        precipitation: NOAAPrecipitationWithFertilizerInput,
    ):
        self.temperature = temperature
        self.precipitation = precipitation

    def linear_regression_temperature_precipitation_vs_fertilizer(
        self,
        country_name: str,
        fertilizer_type: str,
        year_min: int = 1990,
        year_max: int = 2023,
        save_path: str = "",
        show_plot: bool = True,
    ):
        fertilizer_dst = self.temperature.generate_fertilizer_year_data(
            self.temperature.fertilizer_dataset[
                (
                    self.temperature.fertilizer_dataset["Item Code"]
                    == self.temperature.turn_fertilizer_type_into_code(fertilizer_type)
                )
                & (
                    self.temperature.fertilizer_dataset["Area Code"]
                    == self.temperature.turn_country_name_into_code(country_name)
                )
                & (
                    self.temperature.fertilizer_dataset["Element Code"]
                    == self.temperature.turn_element_name_into_code("Agricultural Use")
                )
            ]
        )
        fertilizer_dst = fertilizer_dst[
            (fertilizer_dst["Year"] >= year_min) & (fertilizer_dst["Year"] <= year_max)
        ]

        if "Y1961" in self.temperature.dataset.columns:
            self.temperature.dataset = (
                self.temperature.change_month_values_to_yearly_values(
                    self.temperature.dataset
                )
            )

        temperature_dst = (
            self.temperature.generate_each_year_mean_and_median_temperature_values(
                country_name
            )
        )
        temperature_dst = temperature_dst[
            (temperature_dst["Year"] >= year_min)
            & (temperature_dst["Year"] <= year_max)
        ]

        precipitation_dst = (
            self.precipitation.generate_each_year_total_precipitation_values(
                country_name, year_min, year_max
            )
        )

        merged_temperature_precipitation = pd.merge(
            temperature_dst, precipitation_dst, on="Year", how="inner"
        )

        merged_temperature_precipitation = merged_temperature_precipitation.sort_values(
            by="Year"
        )
        fertilizer_dst = fertilizer_dst.sort_values(by="Year")

        X = merged_temperature_precipitation[["Total Precipitation", "Mean"]]
        y = fertilizer_dst["Value"]

        X = X.fillna(X.mean())
        y = y.fillna(y.mean())

        scaler_X = StandardScaler()
        X_scaled = scaler_X.fit_transform(X)

        scaler_y = StandardScaler()
        y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=0.1, random_state=42
        )

        y_train = pd.Series(y_train).fillna(pd.Series(y_train).mean())
        y_test = pd.Series(y_test).fillna(pd.Series(y_test).mean())

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        self.plot_linear(
            country_name,
            fertilizer_dst["Year"],
            y_scaled,
            X_scaled,
            model.predict(X_scaled),
            model,
            fertilizer_type,
            year_min,
            year_max,
            r2,
            rmse,
            show_plot=show_plot,
            save_path=save_path,
        )

    def xgboost_temperature_precipitation_vs_fertilizer(
        self,
        country_name: str,
        fertilizer_type: str,
        year_min: int = 1990,
        year_max: int = 2023,
    ):
        fertilizer_dst = self.temperature.generate_fertilizer_year_data(
            self.temperature.fertilizer_dataset[
                (
                    self.temperature.fertilizer_dataset["Item Code"]
                    == self.temperature.turn_fertilizer_type_into_code(fertilizer_type)
                )
                & (
                    self.temperature.fertilizer_dataset["Area Code"]
                    == self.temperature.turn_country_name_into_code(country_name)
                )
                & (
                    self.temperature.fertilizer_dataset["Element Code"]
                    == self.temperature.turn_element_name_into_code("Agricultural Use")
                )
            ]
        )
        fertilizer_dst = fertilizer_dst[
            (fertilizer_dst["Year"] >= year_min) & (fertilizer_dst["Year"] <= year_max)
        ]

        if "Y1961" in self.temperature.dataset.columns:
            self.temperature.dataset = (
                self.temperature.change_month_values_to_yearly_values(
                    self.temperature.dataset
                )
            )

        temperature_dst = (
            self.temperature.generate_each_year_mean_and_median_temperature_values(
                country_name
            )
        )
        temperature_dst = temperature_dst[
            (temperature_dst["Year"] >= year_min)
            & (temperature_dst["Year"] <= year_max)
        ]

        precipitation_dst = (
            self.precipitation.generate_each_year_total_precipitation_values(
                country_name, year_min, year_max
            )
        )

        merged_temperature_precipitation = pd.merge(
            temperature_dst, precipitation_dst, on="Year", how="inner"
        )

        merged_temperature_precipitation = merged_temperature_precipitation.sort_values(
            by="Year"
        )
        fertilizer_dst = fertilizer_dst.sort_values(by="Year")

        X = merged_temperature_precipitation[["Total Precipitation", "Mean"]]
        y = fertilizer_dst["Value"]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.1, random_state=42
        )

        y_train = y_train.fillna(y_train.mean())
        y_test = y_test.fillna(y_test.mean())

        xgb_model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            n_jobs=-1,
        )

        print("\n--- Training XGBoost Model ---")
        xgb_model.fit(X_train, y_train)

        y_pred = xgb_model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        print("\n--- XGBoost Performance ---")
        print(f"R² Score: {r2:.4f} (Closer to 1.0 is better)")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")

        plt.figure(figsize=(10, 5))
        plot_importance(
            xgb_model,
            max_num_features=10,
            importance_type="weight",
            title="What drives Fertilizer Usage? - Feature Importance",
            show_values=False,
            grid=False,
        )
        plt.show()

        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred, alpha=0.3, color="purple")
        plt.plot(
            [y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2
        )
        plt.xlabel("Actual Fertilizer Usage")
        plt.ylabel("Predicted Usage")
        plt.title("Actual vs Predicted (XGBoost)")
        plt.show()

    def polynomial_temperature_precipitation_vs_fertilizer(
        self,
        country_name: str,
        fertilizer_type: str,
        degree: int = 2,
        year_min: int = 1990,
        year_max: int = 2023,
        save_path: str = None,
        show_plot: bool = True,
        smooth_first_graph: bool = False,
    ):
        fertilizer_dst = self.temperature.generate_fertilizer_year_data(
            self.temperature.fertilizer_dataset[
                (
                    self.temperature.fertilizer_dataset["Item Code"]
                    == self.temperature.turn_fertilizer_type_into_code(fertilizer_type)
                )
                & (
                    self.temperature.fertilizer_dataset["Area Code"]
                    == self.temperature.turn_country_name_into_code(country_name)
                )
                & (
                    self.temperature.fertilizer_dataset["Element Code"]
                    == self.temperature.turn_element_name_into_code("Agricultural Use")
                )
            ]
        )
        fertilizer_dst = fertilizer_dst[
            (fertilizer_dst["Year"] >= year_min) & (fertilizer_dst["Year"] <= year_max)
        ]

        if "Y1961" in self.temperature.dataset.columns:
            self.temperature.dataset = (
                self.temperature.change_month_values_to_yearly_values(
                    self.temperature.dataset
                )
            )

        temperature_dst = (
            self.temperature.generate_each_year_mean_and_median_temperature_values(
                country_name
            )
        )
        temperature_dst = temperature_dst[
            (temperature_dst["Year"] >= year_min)
            & (temperature_dst["Year"] <= year_max)
        ]

        precipitation_dst = (
            self.precipitation.generate_each_year_total_precipitation_values(
                country_name, year_min, year_max
            )
        )

        merged_temperature_precipitation = pd.merge(
            temperature_dst, precipitation_dst, on="Year", how="inner"
        )

        merged_temperature_precipitation = merged_temperature_precipitation.sort_values(
            by="Year"
        )
        fertilizer_dst = fertilizer_dst.sort_values(by="Year")

        X = merged_temperature_precipitation[["Total Precipitation", "Mean"]]
        y = fertilizer_dst["Value"]

        y = y.fillna(y.mean())
        X = X.fillna(X.mean())

        poly_features = PolynomialFeatures(degree=degree)
        X_poly = poly_features.fit_transform(X)

        scaler_y = StandardScaler()
        y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

        model = LinearRegression()
        model.fit(X_poly, y_scaled)

        y_pred = model.predict(X_poly)
        r2 = r2_score(y_scaled, y_pred)
        rmse = mean_squared_error(y_scaled, y_pred)
        mae = mean_absolute_error(y_scaled, y_pred)

        self.plot_polynomial(
            country_name,
            fertilizer_dst["Year"],
            y_scaled,
            X_poly,
            y_pred,
            model,
            poly_features,
            fertilizer_type,
            year_min,
            year_max,
            r2,
            rmse,
            degree,
            save_path,
            show_plot,
            smooth_first_graph,
        )

    def save_selected_countries_evaluation_results(
        self,
        country_list: list,
        year_min: int = 1990,
        year_max: int = 2023,
        evaluation_functions: list = ["linear_regression", "polynomial_regression"],
        show_plot: bool = False,
        isTutkuDataset : bool = False,
    ):
        if isTutkuDataset:
            fertilizer_type_list = pd.read_excel("./faodatas/fertilizeruse.xls", sheet_name="Table4").columns[1:].tolist()
        else:
            fertilizer_type_list = (
                pd.read_csv(
                    "faodatas/Inputs_FertilizersProduct_E_All_Data/Inputs_FertilizersProduct_E_ItemCodes.csv"
                )["Item"]
                .unique()
                .tolist()
            )
        
        selected_functions = self.turn_evaluation_functions(evaluation_functions)

        for country in tqdm(country_list, desc="Evaluating Countries"):
            
            if isTutkuDataset:
                save_parent_dir = f"outputs/evaluations/tutku_dataset/{country}"
            else:
                save_parent_dir = f"outputs/evaluations/{country}"
            
            missing_fertilizer_types = []
            for fertilizer in tqdm(fertilizer_type_list, desc=f"Evaluating Fertilizers for {country}"):
                
                
                for func in selected_functions:
                    if isTutkuDataset:
                        save_path = f"outputs/evaluations/tutku_dataset/{country}/{country.replace(' ', '_')}_{fertilizer.replace(' ', '_')}_{func.__name__}.png"
                    else:
                        save_path = f"outputs/evaluations/{country}/{country.replace(' ', '_')}_{fertilizer.replace(' ', '_')}_{func.__name__}.png"
                    
                    try:
                        if isTutkuDataset:
                            func(
                                fertilizer_type=fertilizer,
                                year_min=year_min,
                                year_max=year_max,
                                save_path=save_path,
                                show_plot=show_plot,
                            )
                        else:
                            func(
                                country_name=country,
                                fertilizer_type=fertilizer,
                                year_min=year_min,
                                year_max=year_max,
                                save_path=save_path,
                                show_plot=show_plot,
                            )
                    except Exception as e:
                        missing_fertilizer_types.append(f"{fertilizer} - {func.__name__}")
                        print(f"Evaluation Failed for {country} with {fertilizer} - {func.__name__}: {e}")
            
            if missing_fertilizer_types:
                import os
                os.makedirs(os.path.dirname(f"{save_parent_dir}/missing_fertilizer_types.txt"), exist_ok=True)
                
                country_missing_file = open(f"{save_parent_dir}/missing_fertilizer_types.txt", "w")
                for item in missing_fertilizer_types:
                    country_missing_file.write(f"{item}\n")
                country_missing_file.close()


    # For US Evaluation We have another dataset so we would use different dataset to get better accuracy in evaluation

    def us_linear_regression_temperature_precipitation_vs_fertilizer(
        self, fertilizer_type: str, year_min: int = 1979, year_max: int = 2015, save_path: str = None, show_plot: bool = True,
    ):

        us_fertilizer_dst = pd.read_excel(
            "./faodatas/fertilizeruse.xls", sheet_name="Table4"
        )
        us_fertilizer_dst = us_fertilizer_dst[[fertilizer_type, "Year ending June 30"]]
        us_fertilizer_dst = us_fertilizer_dst.rename(columns={fertilizer_type: "Value"})
        us_fertilizer_dst = us_fertilizer_dst.rename(
            columns={"Year ending June 30": "Year"}
        )
        us_fertilizer_dst = us_fertilizer_dst[
            (us_fertilizer_dst["Year"] >= year_min)
            & (us_fertilizer_dst["Year"] <= year_max)
        ]

        if "Y1961" in self.temperature.dataset.columns:
            self.temperature.dataset = (
                self.temperature.change_month_values_to_yearly_values(
                    self.temperature.dataset
                )
            )

        us_temperature_dataset = (
            self.temperature.generate_each_year_mean_and_median_temperature_values(
                "United States", min_year=year_min, max_year=year_max
            )
        )
        us_temperature_dataset = us_temperature_dataset[
            (us_temperature_dataset["Year"] >= year_min)
            & (us_temperature_dataset["Year"] <= year_max)
        ]

        us_precipitation_dataset = (
            self.precipitation.generate_each_year_total_precipitation_values(
                "United States", year_min, year_max
            )
        )
        us_precipitation_dataset = us_precipitation_dataset[
            (us_precipitation_dataset["Year"] >= year_min)
            & (us_precipitation_dataset["Year"] <= year_max)
        ]

        merged_temperature_precipitation = pd.merge(
            us_temperature_dataset, us_precipitation_dataset, on="Year", how="inner"
        )

        merged_temperature_precipitation = merged_temperature_precipitation.sort_values(
            by="Year"
        )
        us_fertilizer_dst = us_fertilizer_dst.sort_values(by="Year")

        X = merged_temperature_precipitation[["Total Precipitation", "Mean"]]
        y = us_fertilizer_dst["Value"]

        X = X.fillna(X.mean())
        y = y.fillna(y.mean())

        scalerX = StandardScaler()
        X_scaled = scalerX.fit_transform(X)

        scalery = StandardScaler()
        y_scaled = scalery.fit_transform(y.values.reshape(-1, 1)).flatten()

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=0.1, random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        print("\n--- Model Results ---")
        print(f"R² Score: {r2:.4f} (How well the model explains variance)")
        print(f"RMSE: {rmse:.2f}")

        print("\n--- Coefficients ---")
        print(f"Intercept: {model.intercept_:.2f}")
        print(f"Coefficient (Temp Change): {model.coef_[0]:.2f}")
        print(f"Coefficient (Precipitation): {model.coef_[1]:.2f}")

        print("\n--- Interpretation ---")
        if model.coef_[0] > 0:
            print(
                "📈 Positive Correlation: As Temperature rises, Fertilizer usage tends to INCREASE."
            )
        else:
            print(
                "📉 Negative Correlation: As Temperature rises, Fertilizer usage tends to DECREASE."
            )

        if model.coef_[1] > 0:
            print(
                "📈 Positive Correlation: As Precipitation increases, Fertilizer usage tends to INCREASE."
            )
        else:
            print(
                "📉 Negative Correlation: As Precipitation increases, Fertilizer usage tends to DECREASE."
            )

        self.plot_linear(
            "United States",
            us_fertilizer_dst["Year"],
            y_scaled,
            X_scaled,
            model.predict(X_scaled),
            model,
            fertilizer_type,
            year_min,
            year_max,
            r2,
            rmse,
            show_plot=show_plot,
            save_path=save_path,
        )

    def us_xgboost_temperature_precipitation_vs_fertilizer(
        self, fertilizer_type: str, year_min: int = 1990, year_max: int = 2023, save_path : str = None, show_plot: bool = True,
    ):

        us_fertilizer_dst = pd.read_excel(
            "./faodatas/fertilizeruse.xls", sheet_name="Table4"
        )
        us_fertilizer_dst = us_fertilizer_dst[[fertilizer_type, "Year ending June 30"]]
        us_fertilizer_dst = us_fertilizer_dst.rename(columns={fertilizer_type: "Value"})
        us_fertilizer_dst = us_fertilizer_dst.rename(
            columns={"Year ending June 30": "Year"}
        )
        us_fertilizer_dst = us_fertilizer_dst[
            (us_fertilizer_dst["Year"] >= year_min)
            & (us_fertilizer_dst["Year"] <= year_max)
        ]

        if "Y1961" in self.temperature.dataset.columns:
            self.temperature.dataset = (
                self.temperature.change_month_values_to_yearly_values(
                    self.temperature.dataset
                )
            )

        us_temperature_dataset = (
            self.temperature.generate_each_year_mean_and_median_temperature_values(
                "United States", min_year=year_min, max_year=year_max
            )
        )
        us_temperature_dataset = us_temperature_dataset[
            (us_temperature_dataset["Year"] >= year_min)
            & (us_temperature_dataset["Year"] <= year_max)
        ]

        us_precipitation_dataset = (
            self.precipitation.generate_each_year_total_precipitation_values(
                "United States", year_min, year_max
            )
        )
        us_precipitation_dataset = us_precipitation_dataset[
            (us_precipitation_dataset["Year"] >= year_min)
            & (us_precipitation_dataset["Year"] <= year_max)
        ]

        merged_temperature_precipitation = pd.merge(
            us_temperature_dataset, us_precipitation_dataset, on="Year", how="inner"
        )

        merged_temperature_precipitation = merged_temperature_precipitation.sort_values(
            by="Year"
        )
        us_fertilizer_dst = us_fertilizer_dst.sort_values(by="Year")

        X = merged_temperature_precipitation[["Total Precipitation", "Mean"]]
        y = us_fertilizer_dst["Value"]

        X = X.fillna(X.mean())
        y = y.fillna(y.mean())

        scalerX = StandardScaler()
        X_scaled = scalerX.fit_transform(X)

        scalery = StandardScaler()
        y_scaled = scalery.fit_transform(y.values.reshape(-1, 1)).flatten()

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=0.1, random_state=42
        )

        xgb_model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            n_jobs=-1,
        )

        print("\n--- Training XGBoost Model ---")
        xgb_model.fit(X_train, y_train)

        y_pred = xgb_model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        # print("\n--- XGBoost Performance ---")
        # print(f"R² Score: {r2:.4f} (Closer to 1.0 is better)")
        # print(f"RMSE: {rmse:.2f}")
        # print(f"MAE: {mae:.2f}")

        # plt.figure(figsize=(10,5))
        # plot_importance(xgb_model, max_num_features=10, importance_type='weight', title='What drives Fertilizer Usage? - Feature Importance', show_values=False, grid=False)
        # plt.show()

        # plt.figure(figsize=(10, 6))
        # plt.scatter(y_test, y_pred, alpha=0.3, color='purple')
        # plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        # plt.xlabel('Actual Fertilizer Usage')
        # plt.ylabel('Predicted Usage')
        # plt.title('Actual vs Predicted (XGBoost)')
        # plt.show()

    def us_polynomial_temperature_precipitation_vs_fertilizer(
        self,
        fertilizer_type: str,
        degree: int = 2,
        year_min: int = 1979,
        year_max: int = 2015,
        save_path: str = None,
        show_plot: bool = True,
    ):
        us_fertilizer_dst = pd.read_excel(
            "./faodatas/fertilizeruse.xls", sheet_name="Table4"
        )
        us_fertilizer_dst = us_fertilizer_dst[[fertilizer_type, "Year ending June 30"]]
        us_fertilizer_dst = us_fertilizer_dst.rename(columns={fertilizer_type: "Value"})
        us_fertilizer_dst = us_fertilizer_dst.rename(
            columns={"Year ending June 30": "Year"}
        )
        us_fertilizer_dst = us_fertilizer_dst[
            (us_fertilizer_dst["Year"] >= year_min)
            & (us_fertilizer_dst["Year"] <= year_max)
        ]

        if "Y1961" in self.temperature.dataset.columns:
            self.temperature.dataset = (
                self.temperature.change_month_values_to_yearly_values(
                    self.temperature.dataset
                )
            )

        us_temperature_dataset = (
            self.temperature.generate_each_year_mean_and_median_temperature_values(
                "United States", min_year=year_min, max_year=year_max
            )
        )
        us_temperature_dataset = us_temperature_dataset[
            (us_temperature_dataset["Year"] >= year_min)
            & (us_temperature_dataset["Year"] <= year_max)
        ]

        us_precipitation_dataset = (
            self.precipitation.generate_each_year_total_precipitation_values(
                "United States", year_min, year_max
            )
        )
        us_precipitation_dataset = us_precipitation_dataset[
            (us_precipitation_dataset["Year"] >= year_min)
            & (us_precipitation_dataset["Year"] <= year_max)
        ]

        merged_temperature_precipitation = pd.merge(
            us_temperature_dataset, us_precipitation_dataset, on="Year", how="inner"
        )

        merged_temperature_precipitation = merged_temperature_precipitation.sort_values(
            by="Year"
        )
        us_fertilizer_dst = us_fertilizer_dst.sort_values(by="Year")

        X = merged_temperature_precipitation[["Total Precipitation", "Mean"]]
        y = us_fertilizer_dst["Value"]

        X = X.fillna(X.mean())
        y = y.fillna(y.mean())

        scalery = StandardScaler()
        y_scaled = scalery.fit_transform(y.values.reshape(-1, 1)).flatten()
        
        poly_features = PolynomialFeatures(degree=degree)
        X_poly = poly_features.fit_transform(X)
        

        model = LinearRegression()
        model.fit(X_poly, y_scaled)

        y_pred = model.predict(X_poly)
        r2 = r2_score(y_scaled, y_pred)
        rmse = mean_squared_error(y_scaled, y_pred)
        mae = mean_absolute_error(y_scaled, y_pred)
        

        self.plot_polynomial(
            "United States",
            us_fertilizer_dst["Year"],
            y_scaled,
            X_poly,
            model.predict(X_poly),
            model,
            poly_features,
            fertilizer_type,
            year_min,
            year_max,
            r2,
            rmse,
            degree,
            save_path,
            show_plot,
        )

    def most_affected_countries_from_climate_change(
        self,
        num_k: int = 3,
        is_finding_best: bool = False,
        year_min: int = 1990,
        year_max: int = 2023,
    ):
        if is_finding_best:
            pass
        else:
            most_affected_from_temp = self.temperature.find_and_cluster_counties_depending_on_temperature_change(
                year_min=year_min,
                year_max=year_max,
                num_k=num_k,
                is_finding_best=is_finding_best,
            )
            most_affected_from_precip = self.precipitation.find_and_cluster_countries_depending_on_precipitation_change(
                year_min=year_min,
                year_max=year_max,
                num_k=num_k,
                is_finding_best=is_finding_best,
            )

            for key in most_affected_from_temp.keys():
                most_affected_from_temp[key] = list(most_affected_from_temp[key])

            for key in most_affected_from_precip.keys():
                most_affected_from_precip[key] = list(most_affected_from_precip[key])

            fertilizer_countries = [
                "Democratic Republic of the Congo",
                "Congo",
                "Democratic People's Republic of Korea",
                "Republic of Moldova",
                "Saint Vincent and the Grenadines",
                "Venezuela (Bolivarian Republic of)",
                "Viet Nam",
                "Republic of Korea",
                "Netherlands (Kingdom of the)",
                "Saint Lucia",
                "Russian Federation",
                "United Republic of Tanzania",
                "Bolivia (Plurinational State of)",
                "Syrian Arab Republic",
                "Saint Kitts and Nevis",
                "Iran (Islamic Republic of)",
                "China, Taiwan Province of",
                "China, mainland",
                "United Kingdom of Great Britain and Northern Ireland",
                "United States of America",
                "Lao People's Democratic Republic",
            ]
            precipitation_countries = [
                "DR Congo",
                "Congo Republic",
                "North Korea",
                "Moldova",
                "St. Vincent and the Grenadines",
                "Venezuela",
                "Vietnam",
                "South Korea",
                "Netherlands",
                "St. Lucia",
                "Russia",
                "Tanzania",
                "Bolivia",
                "Syria",
                "St. Kitts and Nevis",
                "Iran",
                "Taiwan",
                "China",
                "United Kingdom",
                "United States",
                "Laos",
            ]
            for f in range(len(fertilizer_countries)):
                for k in most_affected_from_temp.keys():
                    if fertilizer_countries[f] in most_affected_from_temp[k]:
                        most_affected_from_temp[k].remove(fertilizer_countries[f])
                        most_affected_from_temp[k].append(precipitation_countries[f])

            print("\n--- Most Affected Countries from Temperature Change ---")
            print(" - ".join(most_affected_from_temp["High Temperature Impact"]))

            print("\n--- Most Affected Countries from Precipitation Change ---")
            print(
                " - ".join(
                    most_affected_from_precip["Decreased Precipitation (Drought Risk)"]
                )
            )

            print(
                "\n--- Countries Affected by Both Temperature and Precipitation Changes ---"
            )
            affected_both = set(
                most_affected_from_temp["High Temperature Impact"]
            ).intersection(
                set(most_affected_from_precip["Decreased Precipitation (Drought Risk)"])
            )
            print(" - ".join(affected_both))

    def turn_evaluation_functions(self, evalution_functions: list = []):
        evalution_functions_dict = {
            "us_linear_regression": self.us_linear_regression_temperature_precipitation_vs_fertilizer,
            "us_xgboost": self.us_xgboost_temperature_precipitation_vs_fertilizer,
            "us_polynomial_regression": self.us_polynomial_temperature_precipitation_vs_fertilizer,
            "linear_regression": self.linear_regression_temperature_precipitation_vs_fertilizer,
            "xgboost": self.xgboost_temperature_precipitation_vs_fertilizer,
            "polynomial_regression": self.polynomial_temperature_precipitation_vs_fertilizer,
        }
        selected_functions = []
        for func_name in evalution_functions:
            if func_name in evalution_functions_dict:
                selected_functions.append(evalution_functions_dict[func_name])
        return selected_functions

    def plot_linear(
        self,
        country_name,
        years,
        y_scaled,
        X_scaled,
        y_pred_all,
        model,
        fertilizer_type: str,
        year_min: int = 1990,
        year_max: int = 2023,
        r2: float = 0.0,
        rmse: float = 0.0,
        save_path: str = None,
        show_plot: bool = True,
    ):

        # 1. Main plot: Actual vs Predicted (Time Series)

        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(
            years,
            y_scaled,
            "o-",
            color="blue",
            label="Actual Fertilizer Usage",
            markersize=8,
            linewidth=2,
            alpha=0.7,
        )
        ax1.plot(
            years,
            y_pred_all,
            "s--",
            color="red",
            label="Predicted (Linear Regression)",
            markersize=6,
            linewidth=2,
            alpha=0.7,
        )
        ax1.set_xlabel("Year", fontsize=12, fontweight="bold")
        ax1.set_ylabel("Fertilizer Usage (Scaled)", fontsize=12, fontweight="bold")
        ax1.set_title(
            f"{country_name} {fertilizer_type} - Actual vs Predicted Usage ({year_min}-{year_max})",
            fontsize=14,
            fontweight="bold",
        )
        ax1.legend(loc="best", fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax1.text(
            0.02,
            0.98,
            f"R² = {r2:.4f}\nRMSE = {rmse:.4f}",
            transform=ax1.transAxes,
            fontsize=11,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        # 2. Scatter: Actual vs Predicted
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.scatter(
            y_scaled, y_pred_all, alpha=0.6, color="purple", s=100, edgecolors="black"
        )
        min_val = min(y_scaled.min(), y_pred_all.min())
        max_val = max(y_scaled.max(), y_pred_all.max())
        ax2.plot(
            [min_val, max_val],
            [min_val, max_val],
            "r--",
            lw=2,
            label="Perfect Prediction",
        )

        ax2.set_xlabel("Actual (Scaled)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Predicted (Scaled)", fontsize=11, fontweight="bold")
        ax2.set_title("Actual vs Predicted Values", fontsize=12, fontweight="bold")
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

        # 3. Residuals Plot
        ax3 = fig.add_subplot(gs[1, 1])
        residuals = y_scaled - y_pred_all
        ax3.scatter(
            y_pred_all, residuals, alpha=0.6, color="green", s=100, edgecolors="black"
        )
        ax3.axhline(y=0, color="r", linestyle="--", linewidth=2)
        ax3.set_xlabel("Predicted Values (Scaled)", fontsize=11, fontweight="bold")
        ax3.set_ylabel("Residuals", fontsize=11, fontweight="bold")
        ax3.set_title("Residual Plot", fontsize=12, fontweight="bold")
        ax3.grid(True, alpha=0.3)

        # 4. Feature: Temperature vs Fertilizer
        ax4 = fig.add_subplot(gs[1, 2])
        ax4.scatter(
            X_scaled[:, 1],
            y_scaled,
            alpha=0.6,
            color="orange",
            s=100,
            edgecolors="black",
            label="Data Points",
        )
        # Fit line for temperature only
        z = np.polyfit(X_scaled[:, 1], y_scaled, 1)
        p = np.poly1d(z)
        ax4.plot(
            np.sort(X_scaled[:, 1]),
            p(np.sort(X_scaled[:, 1])),
            "r-",
            linewidth=2,
            label=f"Trend (slope={z[0]:.3f})",
        )
        ax4.set_xlabel("Temperature (Scaled)", fontsize=11, fontweight="bold")
        ax4.set_ylabel("Fertilizer Usage (Scaled)", fontsize=11, fontweight="bold")
        ax4.set_title("Temperature Effect", fontsize=12, fontweight="bold")
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)

        # 5. Feature: Precipitation vs Fertilizer
        ax5 = fig.add_subplot(gs[2, 0])
        ax5.scatter(
            X_scaled[:, 0],
            y_scaled,
            alpha=0.6,
            color="cyan",
            s=100,
            edgecolors="black",
            label="Data Points",
        )
        # Fit line for precipitation only
        z2 = np.polyfit(X_scaled[:, 0], y_scaled, 1)
        p2 = np.poly1d(z2)
        ax5.plot(
            np.sort(X_scaled[:, 0]),
            p2(np.sort(X_scaled[:, 0])),
            "r-",
            linewidth=2,
            label=f"Trend (slope={z2[0]:.3f})",
        )
        ax5.set_xlabel("Precipitation (Scaled)", fontsize=11, fontweight="bold")
        ax5.set_ylabel("Fertilizer Usage (Scaled)", fontsize=11, fontweight="bold")
        ax5.set_title("Precipitation Effect", fontsize=12, fontweight="bold")
        ax5.legend(fontsize=9)
        ax5.grid(True, alpha=0.3)

        # 6. Coefficients Bar Chart
        ax6 = fig.add_subplot(gs[2, 1])
        features = ["Precipitation", "Temperature"]
        coefficients = [model.coef_[0], model.coef_[1]]
        colors_bar = ["cyan" if c > 0 else "orange" for c in coefficients]
        bars = ax6.bar(
            features, coefficients, color=colors_bar, alpha=0.7, edgecolor="black"
        )
        ax6.axhline(y=0, color="black", linestyle="-", linewidth=1)
        ax6.set_ylabel("Coefficient Value", fontsize=11, fontweight="bold")
        ax6.set_title("Feature Coefficients", fontsize=12, fontweight="bold")
        ax6.grid(axis="y", alpha=0.3)

        # Add value labels on bars
        for bar, coef in zip(bars, coefficients):
            height = bar.get_height()
            ax6.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{coef:.4f}",
                ha="center",
                va="bottom" if height > 0 else "top",
                fontsize=10,
                fontweight="bold",
            )

        # 7. Distribution of Residuals
        ax7 = fig.add_subplot(gs[2, 2])
        ax7.hist(residuals, bins=15, color="lightcoral", alpha=0.7, edgecolor="black")
        ax7.axvline(x=0, color="red", linestyle="--", linewidth=2)
        ax7.set_xlabel("Residuals", fontsize=11, fontweight="bold")
        ax7.set_ylabel("Frequency", fontsize=11, fontweight="bold")
        ax7.set_title("Residuals Distribution", fontsize=12, fontweight="bold")
        ax7.grid(axis="y", alpha=0.3)

        # Add mean and std annotation
        ax7.text(
            0.05,
            0.95,
            f"Mean: {residuals.mean():.4f}\nStd: {residuals.std():.4f}",
            transform=ax7.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        plt.suptitle(
            f"{country_name} Linear Regression Analysis: {fertilizer_type} vs Climate Variables",
            fontsize=16,
            fontweight="bold",
            y=0.995,
        )

        if save_path:
            import os

            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")

        if show_plot:
            plt.show()
        else:
            plt.close()

    def plot_polynomial(
        self,
        country_name,
        years,
        y_scaled,
        X_poly,
        y_pred_all,
        model,
        poly_features,
        fertilizer_type: str,
        year_min: int = 1990,
        year_max: int = 2023,
        r2: float = 0.0,
        rmse: float = 0.0,
        degree: int = 2,
        save_path: str = None,
        show_plot: bool = True,
        smooth_first_graph : bool = False,
    ):
        """
        Visualizes polynomial regression results with multiple diagnostic plots

        Parameters:
        - country_name: Name of the country
        - years: Year values for x-axis
        - y_scaled: Scaled actual fertilizer usage values
        - X_poly: Polynomial transformed features
        - y_pred_all: Model predictions
        - model: Trained polynomial regression model
        - poly_features: PolynomialFeatures object used for transformation
        - fertilizer_type: Name of fertilizer type
        - year_min, year_max: Year range
        - r2: R² score
        - rmse: Root mean squared error
        - degree: Polynomial degree
        """

        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

        # 1. Main plot: Actual vs Predicted (Time Series)
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(
            years,
            y_scaled,
            "o-",
            color="blue",
            label="Actual Fertilizer Usage",
            markersize=8,
            linewidth=2,
            alpha=0.7,
        )
        if smooth_first_graph:
            sort_idx = np.argsort(years)
            ax1.plot(
                years[sort_idx],
                y_pred_all[sort_idx],
                "s--",
                color="red",
                label=f"Predicted (Polynomial Degree {degree})",
                markersize=6,
                linewidth=2,
                alpha=0.7,
            )
        else:
            ax1.plot(
                years,
                y_pred_all,
                "s--",
                color="red",
                label=f"Predicted (Polynomial Degree {degree})",
                markersize=6,
                linewidth=2,
                alpha=0.7,
            )
        ax1.set_xlabel("Year", fontsize=12, fontweight="bold")
        ax1.set_ylabel("Fertilizer Usage (Scaled)", fontsize=12, fontweight="bold")
        ax1.set_title(
            f"{country_name} {fertilizer_type} - Actual vs Predicted Usage ({year_min}-{year_max})",
            fontsize=14,
            fontweight="bold",
        )
        ax1.legend(loc="best", fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax1.text(
            0.02,
            0.98,
            f"R² = {r2:.4f}\nRMSE = {rmse:.4f}\nDegree = {degree}",
            transform=ax1.transAxes,
            fontsize=11,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        # 2. Scatter: Actual vs Predicted
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.scatter(
            y_scaled, y_pred_all, alpha=0.6, color="purple", s=100, edgecolors="black"
        )
        min_val = min(y_scaled.min(), y_pred_all.min())
        max_val = max(y_scaled.max(), y_pred_all.max())
        ax2.plot(
            [min_val, max_val],
            [min_val, max_val],
            "r--",
            lw=2,
            label="Perfect Prediction",
        )

        ax2.set_xlabel("Actual (Scaled)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Predicted (Scaled)", fontsize=11, fontweight="bold")
        ax2.set_title("Actual vs Predicted Values", fontsize=12, fontweight="bold")
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

        # 3. Residuals Plot
        ax3 = fig.add_subplot(gs[1, 1])
        residuals = y_scaled - y_pred_all
        ax3.scatter(
            y_pred_all, residuals, alpha=0.6, color="green", s=100, edgecolors="black"
        )
        ax3.axhline(y=0, color="r", linestyle="--", linewidth=2)
        ax3.set_xlabel("Predicted Values (Scaled)", fontsize=11, fontweight="bold")
        ax3.set_ylabel("Residuals", fontsize=11, fontweight="bold")
        ax3.set_title("Residual Plot", fontsize=12, fontweight="bold")
        ax3.grid(True, alpha=0.3)

        # 4. Residuals vs Year (Time-based pattern check)
        ax4 = fig.add_subplot(gs[1, 2])
        ax4.scatter(
            years, residuals, alpha=0.6, color="brown", s=100, edgecolors="black"
        )
        ax4.axhline(y=0, color="r", linestyle="--", linewidth=2)
        ax4.set_xlabel("Year", fontsize=11, fontweight="bold")
        ax4.set_ylabel("Residuals", fontsize=11, fontweight="bold")
        ax4.set_title("Residuals Over Time", fontsize=12, fontweight="bold")
        ax4.grid(True, alpha=0.3)

        # 5. Feature Coefficients Bar Chart (Top 10 most important)
        ax5 = fig.add_subplot(gs[2, :2])
        feature_names = poly_features.get_feature_names_out(
            ["Total Precipitation", "Mean"]
        )
        coefficients = model.coef_

        # Sort by absolute value and get top 10
        coef_importance = list(zip(feature_names, coefficients))
        coef_importance.sort(key=lambda x: abs(x[1]), reverse=True)
        top_features = coef_importance[: min(10, len(coef_importance))]

        top_names = [f[0] for f in top_features]
        top_coefs = [f[1] for f in top_features]
        colors_bar = ["cyan" if c > 0 else "orange" for c in top_coefs]

        bars = ax5.barh(
            range(len(top_names)),
            top_coefs,
            color=colors_bar,
            alpha=0.7,
            edgecolor="black",
        )
        ax5.set_yticks(range(len(top_names)))
        ax5.set_yticklabels(top_names, fontsize=9)
        ax5.axvline(x=0, color="black", linestyle="-", linewidth=1)
        ax5.set_xlabel("Coefficient Value", fontsize=11, fontweight="bold")
        ax5.set_title(
            f"Top 10 Feature Coefficients (Degree {degree})",
            fontsize=12,
            fontweight="bold",
        )
        ax5.grid(axis="x", alpha=0.3)

        # Add value labels
        for i, (bar, coef) in enumerate(zip(bars, top_coefs)):
            width = bar.get_width()
            ax5.text(
                width,
                i,
                f" {coef:.4f}",
                ha="left" if width > 0 else "right",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

        # 6. Distribution of Residuals
        ax6 = fig.add_subplot(gs[2, 2])
        ax6.hist(residuals, bins=15, color="lightcoral", alpha=0.7, edgecolor="black")
        ax6.axvline(x=0, color="red", linestyle="--", linewidth=2)
        ax6.set_xlabel("Residuals", fontsize=11, fontweight="bold")
        ax6.set_ylabel("Frequency", fontsize=11, fontweight="bold")
        ax6.set_title("Residuals Distribution", fontsize=12, fontweight="bold")
        ax6.grid(axis="y", alpha=0.3)

        # Add mean and std annotation
        ax6.text(
            0.05,
            0.95,
            f"Mean: {residuals.mean():.4f}\nStd: {residuals.std():.4f}\nSkew: {pd.Series(residuals).skew():.4f}",
            transform=ax6.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        # Calculate individual R² scores for precipitation and temperature
        # Precipitation only model
        precip_values = X_poly[:, 1]  # First feature after intercept
        temp_values = X_poly[:, 2]  # Second feature after intercept

        from sklearn.linear_model import LinearRegression as LR

        # Fit precipitation-only polynomial
        poly_precip = PolynomialFeatures(degree=degree)
        X_precip_poly = poly_precip.fit_transform(precip_values.reshape(-1, 1))
        model_precip = LR()
        model_precip.fit(X_precip_poly, y_scaled)
        y_pred_precip = model_precip.predict(X_precip_poly)
        r2_precip = r2_score(y_scaled, y_pred_precip)

        # Fit temperature-only polynomial
        poly_temp = PolynomialFeatures(degree=degree)
        X_temp_poly = poly_temp.fit_transform(temp_values.reshape(-1, 1))
        model_temp = LR()
        model_temp.fit(X_temp_poly, y_scaled)
        y_pred_temp = model_temp.predict(X_temp_poly)
        r2_temp = r2_score(y_scaled, y_pred_temp)

        # 7. Precipitation Effect (Original Feature) with R²
        ax7 = fig.add_subplot(gs[3, 0])
        ax7.scatter(
            precip_values,
            y_scaled,
            alpha=0.6,
            color="cyan",
            s=100,
            edgecolors="black",
            label="Data Points",
        )

        # Sort for smooth line
        sort_idx = np.argsort(precip_values)
        ax7.plot(
            precip_values[sort_idx],
            y_pred_precip[sort_idx],
            "r-",
            linewidth=2,
            label=f"Polynomial Fit (R²={r2_precip:.4f})",
            alpha=0.7,
        )

        ax7.set_xlabel("Precipitation (Scaled)", fontsize=11, fontweight="bold")
        ax7.set_ylabel("Fertilizer Usage (Scaled)", fontsize=11, fontweight="bold")
        ax7.set_title(
            f"Precipitation Effect (Degree {degree})", fontsize=12, fontweight="bold"
        )
        ax7.legend(fontsize=9)
        ax7.grid(True, alpha=0.3)

        # Add R² text box
        ax7.text(
            0.05,
            0.95,
            f"R² = {r2_precip:.4f}",
            transform=ax7.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="lightcyan", alpha=0.8),
        )

        # 8. Temperature Effect (Original Feature) with R²
        ax8 = fig.add_subplot(gs[3, 1])
        ax8.scatter(
            temp_values,
            y_scaled,
            alpha=0.6,
            color="orange",
            s=100,
            edgecolors="black",
            label="Data Points",
        )

        # Sort for smooth line
        sort_idx_temp = np.argsort(temp_values)
        ax8.plot(
            temp_values[sort_idx_temp],
            y_pred_temp[sort_idx_temp],
            "r-",
            linewidth=2,
            label=f"Polynomial Fit (R²={r2_temp:.4f})",
            alpha=0.7,
        )

        ax8.set_xlabel("Temperature (Scaled)", fontsize=11, fontweight="bold")
        ax8.set_ylabel("Fertilizer Usage (Scaled)", fontsize=11, fontweight="bold")
        ax8.set_title(
            f"Temperature Effect (Degree {degree})", fontsize=12, fontweight="bold"
        )
        ax8.legend(fontsize=9)
        ax8.grid(True, alpha=0.3)

        # Add R² text box
        ax8.text(
            0.05,
            0.95,
            f"R² = {r2_temp:.4f}",
            transform=ax8.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
        )

        # 9. Model Complexity Summary with Polynomial Equation
        ax9 = fig.add_subplot(gs[3, 2])
        ax9.axis("off")

        # Calculate additional metrics
        mae = np.mean(np.abs(residuals))
        max_error = np.max(np.abs(residuals))

        # Build polynomial equation string
        equation_parts = [f"{model.intercept_:.4f}"]
        for i, (name, coef) in enumerate(zip(feature_names, coefficients)):
            if abs(coef) > 0.0001:  # Only show significant terms
                sign = "+" if coef > 0 else ""
                # Simplify feature names for display
                display_name = (
                    name.replace("Total Precipitation", "P")
                    .replace("Mean", "T")
                    .replace(" ", "")
                )
                equation_parts.append(f"{sign}{coef:.4f}·{display_name}")

        # Split equation into multiple lines if too long
        equation_line1 = " ".join(equation_parts[: min(3, len(equation_parts))])
        equation_line2 = (
            " ".join(equation_parts[3 : min(6, len(equation_parts))])
            if len(equation_parts) > 3
            else ""
        )
        equation_line3 = " ".join(equation_parts[6:]) if len(equation_parts) > 6 else ""

        summary_text = f"""Model Summary
    ═══════════════════════════
    Polynomial Degree: {degree}
    Total Features: {len(feature_names)}

    Performance Metrics
    ─────────────────────────────
    Combined Model R²: {r2:.4f}
    Precipitation-Only R²: {r2_precip:.4f}
    Temperature-Only R²: {r2_temp:.4f}
    RMSE: {rmse:.4f}
    MAE: {mae:.4f}
    Max Error: {max_error:.4f}

    Residual Statistics
    ─────────────────────────────
    Mean: {residuals.mean():.4f}
    Std Dev: {residuals.std():.4f}
    Min: {residuals.min():.4f}
    Max: {residuals.max():.4f}

    Data Range
    ─────────────────────────────
    Years: {year_min} - {year_max}
    Samples: {len(years)}

    Polynomial Equation (Top Terms)
    ─────────────────────────────
    y = {equation_line1}"""

        if equation_line2:
            summary_text += f"\n    {equation_line2}"
        if equation_line3:
            summary_text += f"\n    {equation_line3}"

        if len(equation_parts) > 9:
            summary_text += f"\n    ... ({len(equation_parts)-9} more terms)"

        ax9.text(
            0.05,
            0.95,
            summary_text,
            transform=ax9.transAxes,
            fontsize=9,
            verticalalignment="top",
            family="monospace",
            bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.3),
        )

        plt.suptitle(
            f"{country_name} Polynomial Regression Analysis: {fertilizer_type} vs Climate Variables (Degree {degree})",
            fontsize=16,
            fontweight="bold",
            y=0.998,
        )

        if save_path:
            import os

            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")

        if show_plot:
            plt.show()
        else:
            plt.close()

