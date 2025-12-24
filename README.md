# FAO Dataset Analysis Framework

A comprehensive Python framework for analyzing FAO (Food and Agriculture Organization) environmental datasets, with specialized support for temperature change, precipitation data analysis, and fertilizer usage evaluation. This project provides powerful tools for data visualization, statistical modeling, machine learning-based clustering, and multi-variable regression analysis.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Core Classes](#core-classes)
  - [FAODataset](#faodataset)
  - [FAOTemperatureDataset](#faotemperaturedataset)
  - [FAODatasetTemperatureWithFertilizerInput](#faodatasettemperaturewithfertilizerinput)
  - [NOAAPrecipitationData](#noaaprecipitationdata)
  - [NOAAPrecipitationWithFertilizerInput](#noaaprecipitationwithfertilizerinput)
  - [Evaluator](#evaluator)
- [Usage Examples](#usage-examples)
- [Supported Models](#supported-models)
- [Data Sources](#data-sources)
- [Visualization Capabilities](#visualization-capabilities)
- [Advanced Features](#advanced-features)

---

## 🎯 Overview

This framework is designed for environmental data scientists and researchers working with FAO datasets. It provides:

- **Automated data preprocessing and cleaning**
- **Multiple regression models** (Linear, Exponential, Polynomial, Logarithmic, Sigmoid, Trigonometric)
- **Multi-variable analysis** (Temperature + Precipitation vs Fertilizer Usage)
- **Model performance comparison** (R², RMSE, MAE metrics)
- **Interactive visualizations** with matplotlib
- **K-Means clustering** for country classification based on environmental trends
- **Time-series analysis** with monthly and yearly aggregations
- **Comprehensive evaluation pipeline** with automated plot saving
- **Modular architecture** for easy extension and maintenance

---

## ✨ Features

### Core Capabilities

- ✅ Multi-model fitting and comparison (8+ regression models)
- ✅ Automated data transformation (wide to long format)
- ✅ Country-specific and comparative analysis
- ✅ Clustering algorithms for pattern recognition (with severity naming)
- ✅ Statistical metrics calculation (R², RMSE, MAE)
- ✅ Customizable plotting with multiple styles
- ✅ Geospatial data integration
- ✅ Progress tracking with tqdm
- ✅ Combined climate-fertilizer relationship analysis
- ✅ Linear and polynomial regression visualization
- ✅ XGBoost machine learning support
- ✅ Automated batch processing and plot saving
- ✅ Smooth curve generation for polynomial models

---

## 🔧 Installation

### Required Dependencies

```bash
# Core scientific computing
pip install pandas numpy scipy

# Machine learning
pip install scikit-learn xgboost

# Visualization
pip install matplotlib tqdm

# Geospatial analysis (for precipitation data)
pip install geopandas geodatasets shapely reverse_geocoder country_converter
```

### Quick Start

```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tqdm.notebook import tqdm

# Import the framework classes (modular structure)
from models.faoDataset import FAODataset
from models.faoTemperatureDataset import FAOTemperatureDataset
from models.faoDatasetTemperatureWithFertilizerInput import FAODatasetTemperatureWithFertilizerInput
from models.noaaPrecipitationData import NOAAPrecipitationData
from models.noaaPrecipitationWithFertilizerInput import NOAAPrecipitationWithFertilizerInput
from models.evulator import Evaluator
```

---

## 📁 Project Structure

```
proj201/
├── models/                          # Modular class architecture
│   ├── constants_methods.py        # Shared constants and utilities
│   ├── faoDataset.py               # Base class for FAO datasets
│   ├── faoTemperatureDataset.py    # Temperature analysis specialization
│   ├── faoDatasetTemperatureWithFertilizerInput.py  # Temp + Fertilizer
│   ├── noaaPrecipitationData.py    # Precipitation analysis
│   ├── noaaPrecipitationWithFertilizerInput.py     # Precip + Fertilizer
│   └── evulator.py                 # Multi-variable evaluation framework
├── faodatas/                        # FAO datasets
│   ├── Environment_Temperature_change_E_All_Data/
│   │   ├── Environment_Temperature_change_E_All_Data.csv
│   │   └── Environment_Temperature_change_E_AreaCodes.csv
│   ├── Inputs_FertilizersProduct_E_All_Data/
│   │   ├── Inputs_FertilizersProduct_E_All_Data.csv
│   │   └── Inputs_FertilizersProduct_E_ItemCodes.csv
│   └── [Other FAO datasets...]
├── PrecipitationData/               # NOAA precipitation data
│   ├── summed_precipitation_data.csv
│   ├── pandas_precipitation_data.csv
│   └── pandas_precipitation_data_country_named.csv
├── outputs/                         # Generated outputs
│   ├── clusters/                    # Clustering results
│   ├── evaluations/                 # Evaluation plots
│   └── tutku_graph/                 # US-specific analysis
├── analysis_of_datasets.ipynb      # Main analysis notebook
└── README.md
```

---

## 🏗️ Core Classes

### FAODataset

**Base class** for all FAO dataset analysis. Provides fundamental functionality for data loading, visualization, and model fitting.

#### Key Methods

##### Data Visualization

```python
def plot_data_of_a_country(self, country_name: str, num_ticks: int = 10, 
                           n_rows: int = 2, n_cols: int = 2, 
                           plot_type: str = 'line')
```
**Purpose**: Visualize all elements (e.g., Production, Area, Yield) for a specific country.

**Parameters**:
- `country_name`: Name of the country to analyze
- `num_ticks`: Number of tick marks on x-axis
- `n_rows`, `n_cols`: Grid layout for subplots
- `plot_type`: 'line' or 'scatter'

**Example**:
```python
# Initialize dataset
dataset = FAODataset(pd.read_csv('data.csv'))

# Plot Turkey's data
dataset.plot_data_of_a_country("Türkiye", num_ticks=5, plot_type='line')
```

---

```python
def plot_data_of_all_countries(self, num_ticks: int = 10, n_rows: int = 3, 
                               n_cols: int = 1, plot_type: str = 'line')
```
**Purpose**: Compare all countries on the same graph for each element.

**Example**:
```python
dataset.plot_data_of_all_countries(num_ticks=4, plot_type='scatter')
```

---

##### Model Fitting Functions

The framework supports **8 different regression models**:

1. **Linear Regression**: `fit_linear_function(X, y)`
2. **Exponential**: `fit_exponential_function(X, y)` - y = a * exp(b * x) + c
3. **Polynomial (2nd degree)**: `fit_polynomial_2nd_degree_function(X, y)` - y = ax² + bx + c
4. **Polynomial (3rd degree)**: `fit_polynomial_3rd_degree_function(X, y)` - y = ax³ + bx² + cx + d
5. **Polynomial (4th degree)**: `fit_polynomial_4th_degree_function(X, y)` - y = ax⁴ + bx³ + cx² + dx + e
6. **Logarithmic**: `fit_logarithmic_function(X, y)` - y = a * log(x) + b
7. **Sigmoid**: `fit_sigmoid_function(X, y)` - y = 1 / (1 + exp(-a(x - b)))
8. **Trigonometric (Sine/Cosine)**: For seasonal patterns

**Return Structure**:
Each fitting function returns a dictionary with:
```python
{
    "params": array,        # Model parameters
    "covariance": array,    # Parameter covariance matrix
    "r2": float,           # R-squared score
    "rmse": float,         # Root Mean Squared Error
    "mae": float,          # Mean Absolute Error
    "preds": array,        # Predicted values
    "color": str           # Color for plotting
}
```

---

##### Utility Methods

```python
def create_ticks(self, steps: int, start: int, end: int) -> np.array
```
**Purpose**: Generate evenly spaced tick marks for axes, ensuring start and end values are included.

```python
def turn_country_name_into_code(self, country_name: str) -> int
```
**Purpose**: Convert country name to FAO Area Code.

```python
def turn_country_code_into_name(self, country_code: int) -> str
```
**Purpose**: Convert FAO Area Code to country name.

---

### FAOTemperatureDataset

**Specialized class** for analyzing temperature change data from FAO. Inherits from `FAODataset`.

#### Initialization

```python
fao_dataset = FAOTemperatureDataset(dataset)
```
**Automatically filters** for temperature change data (Element Code: 7271).

#### Key Methods

##### Data Transformation

```python
def change_month_values_to_yearly_values(self, dst: pd.DataFrame, 
                                         min_year: int = 1961, 
                                         max_year: int = 2024) -> pd.DataFrame
```
**Purpose**: Transform wide-format data (columns Y1961, Y1962, ...) into long format with Year and Value columns.

**Example**:
```python
# Transform monthly data to yearly format
yearly_data = fao_dataset.change_month_values_to_yearly_values(
    dst=temperature_data, 
    min_year=2000, 
    max_year=2024
)
```

---

##### Visualization Methods

```python
def plot_data_of_a_country_for_each_month(self, country_code: int, 
                                          num_ticks: int = 10, 
                                          plot_type: str = 'line')
```
**Purpose**: Plot temperature change for all months combined (1961-2024).

**Example**:
```python
# Plot USA temperature data for all months
fao_dataset.plot_data_of_a_country_for_each_month(
    country_code=840,  # USA
    plot_type='line'
)
```

---

```python
def plot_data_of_a_country_for_a_month(self, country_code: int, 
                                       num_ticks: int = 10, 
                                       plot_type: str = 'line', 
                                       month: str = 'January')
```
**Purpose**: Plot temperature change for a specific month over years.

**Example**:
```python
# Plot Turkey's January temperatures
fao_dataset.plot_data_of_a_country_for_a_month(
    country_code=223,  # Turkey
    month='January',
    plot_type='scatter'
)
```

---

##### Model Fitting and Analysis

```python
def fit_and_plot_for_a_country_a_month(self, country_code: int, 
                                       month: str = 'January', 
                                       models: list = [])
```
**Purpose**: Fit multiple models to a country's temperature data for a specific month and visualize results with performance metrics.

**Parameters**:
- `country_code`: FAO Area Code
- `month`: Month name ('January', 'February', etc.)
- `models`: List of model names to fit

**Available Model Names**:
- `'linear_function'`
- `'exponential_function'`
- `'polynomial_2nd_degree_function'`
- `'polynomial_3rd_degree_function'`
- `'polynomial_4th_degree_function'`
- `'logarithmic_function'`
- `'sigmoid_function'`
- `'trigonometric_sine_function'`
- `'trigonometric_cosine_function'`

**Generates**:
- 2x2 subplot grid showing:
  1. **Data + Model Fits**: Original data with all fitted model curves
  2. **R² Scores Bar Chart**: Model performance comparison
  3. **RMSE Bar Chart**: Root Mean Squared Error comparison
  4. **MAE Bar Chart**: Mean Absolute Error comparison

**Example**:
```python
# Compare 5 models for USA January temperatures
fao_dataset.fit_and_plot_for_a_country_a_month(
    country_code=selected_countries['United States of America'], 
    month='January', 
    models=[
        'linear_function', 
        'exponential_function', 
        'polynomial_2nd_degree_function',
        'polynomial_3rd_degree_function',
        'polynomial_4th_degree_function'
    ]
)
```

**Access Results**:
```python
# Retrieve fitted model results
results = fao_dataset.fitted_models['United States of America_January']
print(results['linear_function']['r2'])  # Print R² score
```

---

```python
def fit_and_plot_for_a_country_mean_of_each_year(self, country_name: str, 
                                                 models: list = ["linear_function"])
```
**Purpose**: Fit models to the **yearly average** temperature (mean of all 12 months).

**Example**:
```python
# Analyze Georgia's yearly average temperature trend
fao_dataset.fit_and_plot_for_a_country_mean_of_each_year(
    country_name="Georgia",
    models=['linear_function', 'polynomial_2nd_degree_function']
)
```

---

##### Clustering Analysis

```python
def find_and_cluster_counties_depending_on_temperature_change(
    self, 
    year_min: int = 1961, 
    year_max: int = 2024, 
    is_finding_best: bool = False, 
    num_k: int = 3, 
    num_tests: int = 10, 
    max_iter: int = 300
) -> dict
```

**Purpose**: Use **K-Means clustering** to group countries based on their temperature change trends (linear regression slopes).

**Algorithm Workflow**:

1. **Calculate yearly means** for each country (average of 12 months)
2. **Fit linear regression** to each country's temperature trend
3. **Extract slope (coefficient)** as the feature for clustering
4. **Apply K-Means** to group countries with similar warming/cooling rates
5. **Visualize clusters** with scatter plot

**Parameters**:
- `year_min`, `year_max`: Time range for analysis
- `is_finding_best`: If True, use Elbow Method to find optimal K
- `num_k`: Number of clusters (default: 3)
- `num_tests`: Number of K values to test for Elbow Method
- `max_iter`: Maximum iterations for K-Means

**Returns**:
- Dictionary mapping cluster IDs to country arrays
- Or WCSS array if `is_finding_best=True`

**Example - Find Optimal K**:
```python
# Use Elbow Method to find best number of clusters
wcss_results = fao_dataset.find_and_cluster_counties_depending_on_temperature_change(
    year_min=2000,
    year_max=2024,
    is_finding_best=True,
    num_tests=10
)
# Plots WCSS vs K graph
```

**Example - Cluster Countries**:
```python
# Cluster countries into 3 groups based on temperature trends
clusters = fao_dataset.find_and_cluster_counties_depending_on_temperature_change(
    year_min=2000,
    year_max=2024,
    num_k=3
)

# View countries in Cluster 0
print("High warming rate countries:", clusters[0])
print("Moderate warming countries:", clusters[1])
print("Low warming countries:", clusters[2])
```

---

### NOAAPrecipitationData

**Specialized class** for analyzing NOAA precipitation data with geospatial features. Inherits from `FAODataset`.

#### Key Features

- **Geospatial coordinate handling** (latitude/longitude)
- **Country matching** using reverse geocoding
- **Precipitation aggregation** by country and time

#### Initialization

```python
precip_dataset = NOAAPrecipitationData(
    pd.read_csv("PrecipitationData/pandas_precipitation_data.csv")
)
```

#### Key Methods

```python
def match_each_country_with_its_coordinates(self) -> None
```
**Purpose**: Use reverse geocoding to assign countries to lat/lon coordinates.

**Uses**:
- `reverse_geocoder` library for coordinate → country lookup
- `country_converter` to standardize country names

**Example**:
```python
precip_dataset.match_each_country_with_its_coordinates()
# Adds "Area ID" and "Area" columns to dataset
```

---

```python
def sum_each_coordinates_precipitation(self) -> None
```
**Purpose**: Aggregate precipitation data by country and time.

**Saves**: `summed_precipitation_data.csv` with columns:
- `Area`: Country name
- `time`: Date
- `Summed Precipitation`: Total precipitation value

---

```python
def find_and_cluster_counties_depending_on_percipitation_change(
    self, 
    year_min: int = 1979, 
    year_max: int = 2025, 
    is_finding_best: bool = False, 
    num_k: int = 3, 
    num_tests: int = 10, 
    max_iter: int = 300
) -> dict
```
**Purpose**: Similar to temperature clustering, but for precipitation trends.

**Cluster Naming**: 
- 💧 Decreased Precipitation
- 🟢 Stable Precipitation  
- 🌧️ Increased Precipitation

---

### FAODatasetTemperatureWithFertilizerInput

**Combined analysis class** for temperature change and fertilizer usage relationships. Inherits from `FAOTemperatureDataset`.

#### Key Features

- **Fertilizer data integration** with temperature analysis
- **Multi-year data transformation** for both datasets
- **Correlation analysis** between climate variables and agricultural inputs

#### Initialization

```python
fertilizer_dataset = pd.read_csv('./faodatas/Inputs_FertilizersProduct_E_All_Data/Inputs_FertilizersProduct_E_All_Data.csv')
temperature_dataset = pd.read_csv('./faodatas/Environment_Temperature_change_E_All_Data/Environment_Temperature_change_E_All_Data.csv')

fao_fertilizer_obj = FAODatasetTemperatureWithFertilizerInput(
    temperature_dataset, 
    fertilizer_dataset
)
```

#### Key Methods

```python
def turn_element_name_into_code(self, element_name: str) -> int
```
**Purpose**: Convert fertilizer element name (e.g., "Agricultural Use") to FAO Element Code.

```python
def turn_fertilizer_type_into_code(self, fertilizer_type: str) -> int
```
**Purpose**: Convert fertilizer type name (e.g., "Urea", "Ammonium nitrate") to Item Code.

```python
def generate_fertilizer_year_data(self, data: pd.DataFrame, 
                                  min_year: int = 1990, 
                                  max_year: int = 2023) -> pd.DataFrame
```
**Purpose**: Transform wide-format fertilizer data (Y1990, Y1991, ...) into long format with Year and Value columns.

```python
def fit_plot_data_of_a_country_for_depending_on_one_fertilizer(
    self,
    country_name: str,
    fertilizer_type: str,
    models: list = ['linear_function'],
    year_min: int = 1990,
    year_max: int = 2023
)
```
**Purpose**: Analyze relationship between temperature change and specific fertilizer usage for a country.

**Available Fertilizer Types**:
- "Urea"
- "Ammonium nitrate (AN)"
- "Calcium ammonium nitrate (CAN) and other mixtures with calcium carbonate"
- "Ammonium sulphate"
- "NPK fertilizers"
- And more...

**Example**:
```python
# Analyze USA's Urea usage vs temperature
fao_fertilizer_obj.fit_plot_data_of_a_country_for_depending_on_one_fertilizer(
    country_name="United States of America",
    fertilizer_type="Urea",
    models=['linear_function', 'polynomial_2nd_degree_function', 'polynomial_3rd_degree_function'],
    year_min=2008,
    year_max=2022
)
```

---

### NOAAPrecipitationWithFertilizerInput

**Combined analysis class** for precipitation and fertilizer usage relationships. Inherits from `NOAAPrecipitationData`.

#### Key Features

- **Precipitation-fertilizer correlation analysis**
- **Geospatial integration** with fertilizer data
- **Multi-variable regression** support

#### Initialization

```python
fertilizer_dataset = pd.read_csv('./faodatas/Inputs_FertilizersProduct_E_All_Data/Inputs_FertilizersProduct_E_All_Data.csv')
precipitation_dataset = pd.read_csv('./PrecipitationData/summed_precipitation_data.csv')

precip_fertilizer_obj = NOAAPrecipitationWithFertilizerInput(
    precipitation_dataset,
    fertilizer_dataset
)
```

#### Key Methods

```python
def fit_plot_data_of_a_country_for_depending_on_one_fertilizer(
    self,
    country_name: str,
    fertilizer_type: str,
    models: list = ['linear_function'],
    year_min: int = 1990,
    year_max: int = 2023
)
```
**Purpose**: Analyze relationship between precipitation and specific fertilizer usage.

**Example**:
```python
# Analyze precipitation vs Ammonium nitrate in USA
precip_fertilizer_obj.fit_plot_data_of_a_country_for_depending_on_one_fertilizer(
    country_name="United States",
    fertilizer_type="Ammonium nitrate (AN)",
    models=['linear_function', 'exponential_function', 'polynomial_2nd_degree_function'],
    year_min=2008,
    year_max=2022
)
```

---

### Evaluator

**Comprehensive evaluation framework** that combines temperature, precipitation, and fertilizer data for multi-variable analysis. This is the most powerful class for holistic climate-agriculture analysis.

#### Key Features

- **Multi-variable regression** (Temperature + Precipitation → Fertilizer Usage)
- **Linear and polynomial regression** with comprehensive visualizations
- **Feature importance analysis**
- **XGBoost machine learning** support
- **Automated plot generation and saving**
- **Batch processing** for multiple countries
- **Individual feature R² scores**
- **US-specific analysis** with custom datasets

#### Initialization

```python
# Initialize component datasets
evaluation_temperature = FAODatasetTemperatureWithFertilizerInput(
    temperature_dataset, 
    fertilizer_dataset
)
evaluation_precipitation = NOAAPrecipitationWithFertilizerInput(
    precipitation_dataset, 
    fertilizer_dataset
)

# Create evaluator
evaluator = Evaluator(evaluation_temperature, evaluation_precipitation)
```

#### Core Methods

##### Linear Regression Analysis

```python
def linear_regression_temperature_precipitation_vs_fertilizer(
    self,
    country_name: str,
    fertilizer_type: str,
    year_min: int = 1990,
    year_max: int = 2023,
    save_path: str = "",
    show_plot: bool = True
)
```
**Purpose**: Perform linear regression analysis with Temperature and Precipitation as features predicting Fertilizer usage.

**Generates**: 7-subplot comprehensive analysis including:
1. **Actual vs Predicted** values
2. **Residuals plot**
3. **Feature importance** (coefficients)
4. **Correlation heatmap**
5. **Temperature vs Fertilizer** scatter
6. **Precipitation vs Fertilizer** scatter
7. **Model summary** with R², RMSE, MAE

**Features**:
- StandardScaler normalization
- Train-test split
- Comprehensive metrics calculation

**Example**:
```python
evaluator.linear_regression_temperature_precipitation_vs_fertilizer(
    country_name="United States",
    fertilizer_type="Urea",
    year_min=2008,
    year_max=2023,
    save_path="./outputs/evaluations/usa_urea_linear.png",
    show_plot=True
)
```

---

##### Polynomial Regression Analysis

```python
def polynomial_temperature_precipitation_vs_fertilizer(
    self,
    country_name: str,
    fertilizer_type: str,
    degree: int = 2,
    year_min: int = 1990,
    year_max: int = 2023,
    save_path: str = "",
    show_plot: bool = True
)
```
**Purpose**: Perform polynomial regression analysis for capturing non-linear relationships.

**Generates**: 9-subplot comprehensive analysis including:
1. **Actual vs Predicted** values
2. **Residuals distribution** histogram
3. **Residuals vs Fitted** scatter
4. **Feature R² scores** (individual feature contributions)
5. **Q-Q plot** for residual normality
6. **Scale-Location plot** (residual spread)
7. **Residuals vs Leverage** (influential points)
8. **Cook's Distance** (outlier detection)
9. **Model Summary** with equation and metrics

**Features**:
- Polynomial feature generation (degree 2-5 supported)
- Individual feature R² calculation
- Smooth curve generation using sorting
- Complete diagnostic plots
- Polynomial equation display

**Example**:
```python
evaluator.polynomial_temperature_precipitation_vs_fertilizer(
    country_name="United States",
    fertilizer_type="Urea",
    degree=3,
    year_min=2008,
    year_max=2022,
    save_path="./outputs/evaluations/usa_urea_poly3.png"
)
```

---

##### US-Specific Linear Regression

```python
def us_linear_regression_temperature_precipitation_vs_fertilizer(
    self,
    fertilizer_type: str,
    year_min: int = 1979,
    year_max: int = 2015,
    save_path: str = "",
    show_plot: bool = True
)
```
**Purpose**: Specialized analysis for United States using custom fertilizer dataset (from external Excel files).

**Data Source**: Uses US-specific fertilizer consumption data with different formatting.

**Example**:
```python
evaluator.us_linear_regression_temperature_precipitation_vs_fertilizer(
    fertilizer_type="Urea",
    year_min=1979,
    year_max=2015,
    save_path="./outputs/tutku_graph/usa_urea_custom.png"
)
```

---

##### US-Specific Polynomial Regression

```python
def us_polynomial_regression_temperature_precipitation_vs_fertilizer(
    self,
    fertilizer_type: str,
    degree: int = 2,
    year_min: int = 1979,
    year_max: int = 2015,
    save_path: str = "",
    show_plot: bool = True
)
```
**Purpose**: Polynomial regression for US-specific data with custom dataset.

---

##### Clustering-Based Country Identification

```python
def most_affected_countries_from_climate_change(
    self,
    year_min: int = 1961,
    year_max: int = 2024
) -> dict
```
**Purpose**: Identify countries most affected by climate change using K-Means clustering on both temperature and precipitation trends.

**Returns**: Dictionary with:
- `'temperature'`: Dict mapping cluster IDs to country arrays
- `'precipitation'`: Dict mapping cluster IDs to country arrays
- `'common'`: Dict with intersection of high-impact countries

**Algorithm**:
1. Clusters countries by temperature change rate
2. Clusters countries by precipitation change rate
3. Identifies countries in high-severity clusters for both
4. Orders clusters by severity (🟢 Low → 🟡 Moderate → 🔴 High)

**Example**:
```python
affected = evaluator.most_affected_countries_from_climate_change(year_min=2000)

print("High temperature impact:", affected['temperature'][2])
print("High precipitation impact:", affected['precipitation'][2])
print("Most affected (both):", affected['common']['both_high'])
```

---

##### Batch Processing

```python
def save_selected_countries_evaluation_results(
    self,
    country_names: list,
    year_min: int = 1990,
    year_max: int = 2023,
    evaluation_functions: list = ["linear_regression", "polynomial_regression"],
    isTutkuDataset: bool = False
)
```
**Purpose**: Automatically generate and save evaluation plots for multiple countries.

**Parameters**:
- `country_names`: List of country names to analyze
- `evaluation_functions`: Functions to run ["linear_regression", "polynomial_regression", "us_linear_regression", "us_polynomial_regression"]
- `isTutkuDataset`: If True, uses US-specific dataset

**Features**:
- Automatic directory creation
- Progress bar with tqdm
- Error handling for missing data
- Organized output structure

**Example**:
```python
# Batch process multiple countries
evaluator.save_selected_countries_evaluation_results(
    country_names=["United States", "France", "Germany", "Italy"],
    year_min=2008,
    year_max=2022,
    evaluation_functions=["linear_regression", "polynomial_regression"]
)
# Saves plots to ./outputs/evaluations/
```

---

##### XGBoost Machine Learning

```python
def xgboost_temperature_precipitation_vs_fertilizer(
    self,
    country_name: str,
    fertilizer_type: str,
    year_min: int = 1990,
    year_max: int = 2023,
    n_estimators: int = 100,
    max_depth: int = 5
)
```
**Purpose**: Apply XGBoost gradient boosting for non-linear relationship modeling.

**Features**:
- Feature importance visualization
- Comprehensive metrics
- Handles complex non-linear patterns

**Example**:
```python
evaluator.xgboost_temperature_precipitation_vs_fertilizer(
    country_name="United States",
    fertilizer_type="Urea",
    year_min=2008,
    year_max=2023,
    n_estimators=150,
    max_depth=6
)
```

---

## 📊 Usage Examples

### Example 1: Basic Temperature Analysis

```python
import pandas as pd
from models.faoTemperatureDataset import FAOTemperatureDataset

# Load dataset
dataset = pd.read_csv('./faodatas/Environment_Temperature_change_E_All_Data/Environment_Temperature_change_E_All_Data.csv')

# Initialize temperature dataset
fao_dataset = FAOTemperatureDataset(dataset)

# Select countries
selected_countries = {}
country_names = ['Türkiye', 'Italy', 'Spain', 'Greece', 'France']

for country_name in country_names:
    country_code = fao_dataset.turn_country_name_into_code(country_name)
    selected_countries[country_name] = country_code

# Plot Turkey's temperature for all months
fao_dataset.plot_data_of_a_country_for_each_month(
    country_code=selected_countries['Türkiye'],
    plot_type='line'
)
```

---

### Example 2: Model Comparison

```python
# Compare multiple models for USA January temperatures
fao_dataset.fit_and_plot_for_a_country_a_month(
    country_code=selected_countries['United States of America'], 
    month='January', 
    models=[
        'linear_function', 
        'exponential_function', 
        'polynomial_2nd_degree_function',
        'logarithmic_function'
    ]
)

# Access the best model
results = fao_dataset.fitted_models['United States of America_January']
best_model = max(results.items(), key=lambda x: x[1]['r2'])
print(f"Best model: {best_model[0]} with R² = {best_model[1]['r2']:.4f}")
```

---

### Example 3: Clustering Analysis

```python
# Find optimal number of clusters using Elbow Method
fao_dataset.find_and_cluster_counties_depending_on_temperature_change(
    year_min=2000,
    is_finding_best=True,
    num_tests=10
)

# Cluster countries into groups with severity naming
clusters = fao_dataset.find_and_cluster_counties_depending_on_temperature_change(
    year_min=2000,
    num_k=3
)

# View clusters with severity names
# 🟢 Low Temperature Impact
# 🟡 Moderate Temperature Impact  
# 🔴 High Temperature Impact
for cluster_id, countries in clusters.items():
    print(f"Cluster {cluster_id}: {countries}")
```

---

### Example 4: Yearly Average Analysis

```python
# Analyze Georgia's yearly temperature trend
fao_dataset.fit_and_plot_for_a_country_mean_of_each_year(
    country_name="Georgia",
    models=[
        'linear_function',
        'polynomial_2nd_degree_function',
        'exponential_function'
    ]
)
```

---

### Example 5: Precipitation Analysis

```python
from models.noaaPrecipitationData import NOAAPrecipitationData

# Load precipitation data
precip_data = pd.read_csv("PrecipitationData/pandas_precipitation_data.csv")
precip_dataset = NOAAPrecipitationData(precip_data)

# Match coordinates to countries
precip_dataset.match_each_country_with_its_coordinates()

# Aggregate by country
precip_dataset.sum_each_coordinates_precipitation()

# Cluster countries by precipitation trends with severity naming
precip_clusters = precip_dataset.find_and_cluster_countries_depending_on_precipitation_change(
    year_min=1990,
    num_k=3
)
# 💧 Decreased Precipitation
# 🟢 Stable Precipitation
# 🌧️ Increased Precipitation
```

---

### Example 6: Temperature-Fertilizer Relationship

```python
from models.faoDatasetTemperatureWithFertilizerInput import FAODatasetTemperatureWithFertilizerInput

# Load datasets
temperature_dataset = pd.read_csv('./faodatas/Environment_Temperature_change_E_All_Data/Environment_Temperature_change_E_All_Data.csv')
fertilizer_dataset = pd.read_csv('./faodatas/Inputs_FertilizersProduct_E_All_Data/Inputs_FertilizersProduct_E_All_Data.csv')

# Initialize combined analyzer
fao_fertilizer_obj = FAODatasetTemperatureWithFertilizerInput(
    temperature_dataset,
    fertilizer_dataset
)

# Analyze USA's Urea usage vs temperature
fao_fertilizer_obj.fit_plot_data_of_a_country_for_depending_on_one_fertilizer(
    country_name="United States of America",
    fertilizer_type="Urea",
    models=['linear_function', 'polynomial_2nd_degree_function', 'polynomial_3rd_degree_function'],
    year_min=2008,
    year_max=2022
)
```

---

### Example 7: Multi-Variable Linear Regression with Evaluator

```python
from models.evulator import Evaluator

# Initialize evaluator with temperature and precipitation analyzers
evaluation_temperature = FAODatasetTemperatureWithFertilizerInput(temperature_dataset, fertilizer_dataset)
evaluation_precipitation = NOAAPrecipitationWithFertilizerInput(precipitation_dataset, fertilizer_dataset)
evaluator = Evaluator(evaluation_temperature, evaluation_precipitation)

# Perform linear regression: Temperature + Precipitation → Fertilizer
evaluator.linear_regression_temperature_precipitation_vs_fertilizer(
    country_name="United States",
    fertilizer_type="Urea",
    year_min=2008,
    year_max=2023,
    save_path="./outputs/evaluations/usa_urea_linear.png",
    show_plot=True
)
```

---

### Example 8: Polynomial Regression with Comprehensive Diagnostics

```python
# Perform 3rd degree polynomial regression with full diagnostic plots
evaluator.polynomial_temperature_precipitation_vs_fertilizer(
    country_name="United States",
    fertilizer_type="Urea",
    degree=3,
    year_min=2008,
    year_max=2022,
    save_path="./outputs/evaluations/usa_urea_poly3.png"
)

# Generates 9 diagnostic plots:
# 1. Actual vs Predicted
# 2. Residuals Distribution
# 3. Residuals vs Fitted
# 4. Feature R² Scores
# 5. Q-Q Plot
# 6. Scale-Location
# 7. Residuals vs Leverage
# 8. Cook's Distance
# 9. Model Summary with polynomial equation
```

---

### Example 9: Identify Most Climate-Affected Countries

```python
# Use clustering to identify countries most affected by climate change
affected = evaluator.most_affected_countries_from_climate_change(year_min=2000)

# Countries with high temperature impact
print("High temperature impact countries:")
print(affected['temperature'][2])  # Highest severity cluster

# Countries with high precipitation impact
print("\nHigh precipitation change countries:")
print(affected['precipitation'][2])

# Countries affected by BOTH
print("\nMost vulnerable countries (both climate factors):")
print(affected['common']['both_high'])
```

---

### Example 10: Batch Processing Multiple Countries

```python
# Automatically generate evaluation plots for multiple countries
evaluator.save_selected_countries_evaluation_results(
    country_names=["United States", "France", "Germany", "Italy", "Spain"],
    year_min=2008,
    year_max=2022,
    evaluation_functions=["linear_regression", "polynomial_regression"]
)

# Saves organized plots to ./outputs/evaluations/
# - usa_linear_regression.png
# - usa_polynomial_regression.png
# - france_linear_regression.png
# - france_polynomial_regression.png
# etc.
```

---

### Example 11: XGBoost Machine Learning Analysis

```python
# Apply gradient boosting for non-linear pattern detection
evaluator.xgboost_temperature_precipitation_vs_fertilizer(
    country_name="United States",
    fertilizer_type="Urea",
    year_min=2008,
    year_max=2023,
    n_estimators=150,
    max_depth=6
)

# Provides feature importance and advanced metrics
```

---

### Example 12: US-Specific Analysis with Custom Dataset

```python
# For United States with specialized fertilizer data
evaluator.us_linear_regression_temperature_precipitation_vs_fertilizer(
    fertilizer_type="Urea",
    year_min=1979,
    year_max=2015,
    save_path="./outputs/tutku_graph/usa_urea_custom.png"
)

# Also available: us_polynomial_regression_temperature_precipitation_vs_fertilizer
```

---

## 🔬 Supported Models

### Linear Models

| Model | Equation | Use Case |
|-------|----------|----------|
| **Linear** | y = mx + b | Simple trends |
| **Logarithmic** | y = a·ln(x) + b | Diminishing growth |

### Polynomial Models

| Model | Equation | Use Case |
|-------|----------|----------|
| **Quadratic** | y = ax² + bx + c | Curved trends |
| **Cubic** | y = ax³ + bx² + cx + d | Complex curves |
| **Quartic** | y = ax⁴ + bx³ + cx² + dx + e | Highly complex patterns |

### Non-Linear Models

| Model | Equation | Use Case |
|-------|----------|----------|
| **Exponential** | y = a·e^(bx) + c | Rapid growth/decay |
| **Sigmoid** | y = 1/(1 + e^(-a(x-b))) | S-curves, saturation |
| **Trigonometric** | y = a·sin(bx + c) + d | Seasonal patterns |

---

## 📈 Visualization Capabilities

### Plot Types

1. **Line Plots**: Continuous trends
2. **Scatter Plots**: Data point distribution
3. **Bar Charts**: Model performance comparison
4. **Clustergrams**: K-Means clustering results
5. **Elbow Plots**: Optimal K finding

### Customization Options

```python
# Adjust tick marks
dataset.create_ticks(steps=5, start=2000, end=2024)

# Custom grid layout
dataset.plot_data_of_a_country(
    country_name="Italy",
    n_rows=2, 
    n_cols=2,
    num_ticks=10
)

# Change plot style
fao_dataset.plot_data_of_a_country_for_a_month(
    country_code=223,
    plot_type='scatter'  # or 'line'
)
```

---

## 🎓 Advanced Features

### Performance Metrics

All model fitting functions return comprehensive metrics:

```python
results = fao_dataset.fit_linear_function(X, y)

# Access metrics
r2_score = results['r2']        # Coefficient of determination (0-1)
rmse = results['rmse']          # Root Mean Squared Error
mae = results['mae']            # Mean Absolute Error
predictions = results['preds']   # Predicted values
```

**Metric Interpretation**:
- **R² (0-1)**: Higher is better. >0.8 indicates excellent fit.
- **RMSE**: Lower is better. Units match your data.
- **MAE**: Lower is better. More robust to outliers than RMSE.

---

### Automated Plot Saving

All evaluation methods support automated plot saving:

```python
# Save without displaying
evaluator.linear_regression_temperature_precipitation_vs_fertilizer(
    country_name="France",
    fertilizer_type="Urea",
    year_min=2008,
    year_max=2022,
    save_path="./outputs/france_analysis.png",
    show_plot=False  # Don't display, just save
)
```

---

### Smooth Curve Generation

Polynomial models use advanced curve smoothing:

```python
# Automatically generates smooth curves by:
# 1. Sorting data points by X values
# 2. Computing predictions on sorted data
# 3. Plotting continuous smooth lines
```

---

### Individual Feature R² Scores

Polynomial regression displays individual feature contributions:

```python
# In polynomial plots, see R² for:
# - Temperature (original)
# - Temperature² (quadratic)
# - Precipitation (original)
# - Precipitation² (quadratic)
# - Temperature × Precipitation (interaction)
```

---

### Cluster Severity Ordering

Clustering algorithms automatically order by severity:

**Temperature Clusters**:
- 🟢 Low Temperature Impact (slow warming)
- 🟡 Moderate Temperature Impact (average warming)
- 🔴 High Temperature Impact (rapid warming)

**Precipitation Clusters**:
- 💧 Decreased Precipitation (drying)
- 🟢 Stable Precipitation (minimal change)
- 🌧️ Increased Precipitation (wetting)

---

### Data Preprocessing

The framework includes a `handle_data()` function that:

- Removes problematic countries (Former USSR, Yugoslavia, etc.)
- Drops NaN values
- Ensures data quality

```python
from models.constants_methods import handle_data

def handle_data(data: pd.DataFrame) -> pd.DataFrame:
    drop_countries = [
        "Falkland Islands (Malvinas)", "Central Asia", 
        "Yugoslav SFR", "USSR", "Ethiopia PDR", 
        "Czechoslovakia", "Belgium-Luxembourg",
        "Serbia and Montenegro", "Sudan (former)"
    ]
    data = data[~data['Area'].isin(drop_countries)]
    data = data.dropna()
    return data
```

---

### Modular Architecture

The project uses a clean modular structure:

```python
# models/constants_methods.py - Shared utilities
colors = ["blue", "orange", "green", ...]
base_dataset_dir = './faodatas/'

# Easy to extend - just inherit from base classes
class MyCustomAnalyzer(FAODataset):
    def my_custom_method(self):
        # Your implementation
        pass
```

---

### Progress Tracking

Long operations show progress bars:

```python
from tqdm.notebook import tqdm

# Automatically shown during:
# - Batch processing multiple countries
# - Large dataset transformations
# - Clustering operations
```

---

## 📊 Data Sources

### FAO Temperature Data

- **Source**: FAO STAT - Environment Domain
- **Dataset**: Environment_Temperature_change_E_All_Data
- **Period**: 1961-2024
- **Format**: Wide format (Y1961, Y1962, ..., Y2024 columns)
- **Elements**: Temperature change in °C
- **Granularity**: Monthly data for each country

### NOAA Precipitation Data

- **Source**: NOAA Climate Data
- **Format**: Lat/Lon coordinates with precipitation values
- **Period**: 1979-2025
- **Units**: Precipitation in mm

---

## 🚀 Best Practices

### 1. Data Loading

```python
# Use constants from the framework
from models.constants_methods import base_dataset_dir

# Load datasets consistently
dataset = pd.read_csv(base_dataset_dir + 'Environment_Temperature_change_E_All_Data/Environment_Temperature_change_E_All_Data.csv')
```

### 2. Model Selection

```python
# Start simple, then increase complexity
models = ['linear_function']  # Start
models = ['linear_function', 'polynomial_2nd_degree_function']  # Add complexity
models = ['linear_function', 'exponential_function', 'logarithmic_function']  # Compare types
```

### 3. Clustering

```python
# Always find optimal K first
fao_dataset.find_and_cluster_counties_depending_on_temperature_change(
    year_min=2000,
    is_finding_best=True  # Find best K
)

# Then cluster with optimal K
clusters = fao_dataset.find_and_cluster_counties_depending_on_temperature_change(
    year_min=2000,
    num_k=3  # Use optimal K from above
)
```

### 4. Evaluation Pipeline

```python
# Use the Evaluator for comprehensive analysis
# 1. Start with linear regression
evaluator.linear_regression_temperature_precipitation_vs_fertilizer(...)

# 2. Try polynomial if linear R² is low
evaluator.polynomial_temperature_precipitation_vs_fertilizer(..., degree=2)

# 3. Use XGBoost for complex non-linear patterns
evaluator.xgboost_temperature_precipitation_vs_fertilizer(...)

# 4. Batch process for multiple countries
evaluator.save_selected_countries_evaluation_results([...])
```

### 5. Performance Optimization

```python
# Use progress bars for long operations
from tqdm.notebook import tqdm

# Limit year range when testing
fao_dataset.change_month_values_to_yearly_values(
    dst=data,
    min_year=2010,  # Instead of 1961
    max_year=2024
)

# Save plots without displaying for batch processing
evaluator.polynomial_temperature_precipitation_vs_fertilizer(
    ...,
    save_path="./outputs/plot.png",
    show_plot=False  # Faster for batch operations
)
```

### 6. Modular Development

```python
# Import only what you need
from models.faoDataset import FAODataset
from models.evulator import Evaluator

# Extend classes for custom functionality
class MyCustomAnalyzer(Evaluator):
    def my_analysis(self):
        # Your custom implementation
        pass
```

---

## 📝 Notes

### Important Constants

```python
ELEMENT_CODE_TEMPERATURE_CHANGE = 7271  # FAO code for temperature change
```

### Coordinate System

Precipitation data uses **0-360° longitude scale**. To convert to -180-180°:

```python
# Uncomment in NOAAPrecipitationData.__init__()
self.dataset["lon"] = self.dataset["lon"].apply(
    lambda x: x - 360 if x > 180 else x
)
```

---

## 🐛 Troubleshooting

### Common Issues

**Issue**: "KeyError: 'Y2024'"
- **Solution**: Check that your dataset includes the year you're analyzing

**Issue**: Model fitting fails with "Optimal parameters not found"
- **Solution**: Try normalizing/scaling your data before fitting
- **Alternative**: Use a different model type

**Issue**: Clustering produces unexpected results
- **Solution**: Use the Elbow Method to find optimal K
- **Check**: Ensure sufficient data points (countries) for clustering

**Issue**: Visualization is too crowded
- **Solution**: Reduce `num_ticks` parameter
- **Alternative**: Filter to fewer countries using `selected_countries`

---

## 📚 References

- **FAO STAT**: [https://www.fao.org/faostat/](https://www.fao.org/faostat/)
- **NOAA Climate Data**: [https://www.noaa.gov/](https://www.noaa.gov/)
- **Scikit-learn Documentation**: [https://scikit-learn.org/](https://scikit-learn.org/)
- **Pandas Documentation**: [https://pandas.pydata.org/](https://pandas.pydata.org/)

---

## 👥 Contributing

This framework is designed for extensibility. To add new models:

1. Create static method for model function
2. Create corresponding `fit_` method
3. Add to `get_selected_models()` dictionary
4. Follow the return dictionary structure

---

## 📄 License

This project is for educational and research purposes. Please cite FAO and NOAA when using their datasets.

---

## 🎯 Quick Reference Card

### Essential Commands

```python
# 1. Load and initialize (modular imports)
from models.faoTemperatureDataset import FAOTemperatureDataset
from models.evulator import Evaluator

dataset = FAOTemperatureDataset(pd.read_csv('data.csv'))

# 2. Visualize single country
dataset.plot_data_of_a_country_for_a_month(country_code=223, month='January')

# 3. Fit models
dataset.fit_and_plot_for_a_country_a_month(
    country_code=223, 
    month='January',
    models=['linear_function', 'polynomial_2nd_degree_function']
)

# 4. Cluster countries with severity naming
clusters = dataset.find_and_cluster_counties_depending_on_temperature_change(num_k=3)
# 🟢 Low → 🟡 Moderate → 🔴 High Temperature Impact

# 5. Multi-variable evaluation
evaluator.polynomial_temperature_precipitation_vs_fertilizer(
    country_name="United States",
    fertilizer_type="Urea",
    degree=3,
    year_min=2008,
    year_max=2022
)

# 6. Batch processing
evaluator.save_selected_countries_evaluation_results(
    country_names=["USA", "France", "Germany"],
    evaluation_functions=["linear_regression", "polynomial_regression"]
)

# 7. Access results
results = dataset.fitted_models['Türkiye_January']['linear_function']
print(f"R²: {results['r2']:.4f}")
```

### Key Features Summary

| Feature | Class | Method |
|---------|-------|--------|
| **Temperature Analysis** | FAOTemperatureDataset | `fit_and_plot_for_a_country_a_month()` |
| **Precipitation Analysis** | NOAAPrecipitationData | `find_and_cluster_countries_depending_on_precipitation_change()` |
| **Temp + Fertilizer** | FAODatasetTemperatureWithFertilizerInput | `fit_plot_data_of_a_country_for_depending_on_one_fertilizer()` |
| **Multi-variable Linear** | Evaluator | `linear_regression_temperature_precipitation_vs_fertilizer()` |
| **Multi-variable Polynomial** | Evaluator | `polynomial_temperature_precipitation_vs_fertilizer()` |
| **Climate Impact Clustering** | Evaluator | `most_affected_countries_from_climate_change()` |
| **Batch Processing** | Evaluator | `save_selected_countries_evaluation_results()` |
| **Machine Learning** | Evaluator | `xgboost_temperature_precipitation_vs_fertilizer()` |

---

**Created by**: Senior Data Analyst & Software Developer  
**Last Updated**: December 2024  
**Version**: 2.0.0

For questions or contributions, please refer to the project repository.
