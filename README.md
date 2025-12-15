# FAO Dataset Analysis Framework

A comprehensive Python framework for analyzing FAO (Food and Agriculture Organization) environmental datasets, with specialized support for temperature change and precipitation data analysis. This project provides powerful tools for data visualization, statistical modeling, and machine learning-based clustering.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Core Classes](#core-classes)
  - [FAODataset](#faodataset)
  - [FAOTemperatureDataset](#faotemperaturedataset)
  - [NOAAPrecipitationData](#noaaprecipitationdata)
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
- **Model performance comparison** (R², RMSE, MAE metrics)
- **Interactive visualizations** with matplotlib
- **K-Means clustering** for country classification based on environmental trends
- **Time-series analysis** with monthly and yearly aggregations

---

## ✨ Features

### Core Capabilities

- ✅ Multi-model fitting and comparison
- ✅ Automated data transformation (wide to long format)
- ✅ Country-specific and comparative analysis
- ✅ Clustering algorithms for pattern recognition
- ✅ Statistical metrics calculation (R², RMSE, MAE)
- ✅ Customizable plotting with multiple styles
- ✅ Geospatial data integration
- ✅ Progress tracking with tqdm

---

## 🔧 Installation

### Required Dependencies

```bash
# Core scientific computing
pip install pandas numpy scipy

# Machine learning
pip install scikit-learn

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

# Import the framework classes
# (Copy the FAODataset, FAOTemperatureDataset, NOAAPrecipitationData classes)
```

---

## 📁 Project Structure

```
proj201/
├── faodatas/
│   └── Environment_Temperature_change_E_All_Data/
│       ├── Environment_Temperature_change_E_All_Data.csv
│       └── Environment_Temperature_change_E_AreaCodes.csv
├── PrecipitationData/
│   ├── summed_precipitation_data.csv
│   └── pandas_precipitation_data.csv
├── analysis_of_datasets.ipynb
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

---

## 📊 Usage Examples

### Example 1: Basic Temperature Analysis

```python
import pandas as pd
from FAODataset import FAOTemperatureDataset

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

# Cluster countries into 4 groups
clusters = fao_dataset.find_and_cluster_counties_depending_on_temperature_change(
    year_min=2000,
    num_k=4
)

# Analyze cluster 0 (highest warming)
for country in clusters[0]:
    print(country)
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
# Load precipitation data
precip_data = pd.read_csv("PrecipitationData/pandas_precipitation_data.csv")
precip_dataset = NOAAPrecipitationData(precip_data)

# Match coordinates to countries
precip_dataset.match_each_country_with_its_coordinates()

# Aggregate by country
precip_dataset.sum_each_coordinates_precipitation()

# Cluster countries by precipitation trends
precip_clusters = precip_dataset.find_and_cluster_counties_depending_on_percipitation_change(
    year_min=1990,
    num_k=3
)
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

### Data Preprocessing

The framework includes a `handle_data()` function that:

- Removes problematic countries (Former USSR, Yugoslavia, etc.)
- Drops NaN values
- Ensures data quality

```python
def handle_data(data: pd.DataFrame) -> pd.DataFrame:
    drop_countries = [
        "Falkland Islands (Malvinas)", "Central Asia", 
        "Yugoslav SFR", "USSR", "Ethiopia PDR", 
        "Czechoslovakia", "Belgium-Luxembourg"
    ]
    data = data[~data['Area'].isin(drop_countries)]
    data = data.dropna()
    return data
```

---

### Color Palette

The framework uses a predefined color palette for multi-country plots:

```python
colors = [
    'blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'gray', 
    'olive', 'cyan', 'dark orange', 'gold', 'lightgreen', 'lightblue', 
    'lightcoral', 'plum', 'salmon', 'turquoise', 'violet', 'wheat', 
    'teal', 'navy', 'maroon', 'lime', 'indigo'
]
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
# Always use absolute or relative paths
base_dir = './faodatas/'
dataset = pd.read_csv(base_dir + 'Environment_Temperature_change_E_All_Data.csv')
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

### 4. Performance Optimization

```python
# Use progress bars for long operations
from tqdm.notebook import tqdm

# Limit year range when testing
fao_dataset.change_month_values_to_yearly_values(
    dst=data,
    min_year=2010,  # Instead of 1961
    max_year=2024
)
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
# 1. Load and initialize
dataset = FAOTemperatureDataset(pd.read_csv('data.csv'))

# 2. Visualize single country
dataset.plot_data_of_a_country_for_a_month(country_code=223, month='January')

# 3. Fit models
dataset.fit_and_plot_for_a_country_a_month(
    country_code=223, 
    month='January',
    models=['linear_function', 'polynomial_2nd_degree_function']
)

# 4. Cluster countries
clusters = dataset.find_and_cluster_counties_depending_on_temperature_change(num_k=3)

# 5. Access results
results = dataset.fitted_models['Türkiye_January']['linear_function']
print(f"R²: {results['r2']:.4f}")
```

---

**Created by**: Senior Data Analyst & Software Developer  
**Last Updated**: December 2025  
**Version**: 1.0.0

For questions or contributions, please refer to the project repository.
