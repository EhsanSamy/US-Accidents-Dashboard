# 🚗 US Accidents Dashboard - Interactive Analysis

**US-Accidents-Dashboard** is a Python-based web application built with **Dash** and **Plotly** to analyze and visualize traffic accident data across the United States. The dashboard provides an interactive interface to explore accident patterns by **time**, **location**, **weather**, **severity**, and **road conditions**, enabling researchers, policymakers, and traffic safety organizations to gain actionable insights.

---

## 🚀 Key Features

- **Interactive Dashboard**: Filter data by date range, state, city, severity, weather, distance, and road features.
- **Key Performance Indicators (KPIs)**: Displays total accidents, most common severity, average distance, average temperature, and last update date.
- **Exploratory Data Analysis (EDA)**: 
- **Geospatial Analysis**: Interactive map showing accident locations (sampled to 2,000 points for performance).
- **Tabbed Navigation**:
  - **Overview**: Summary of accident severity, state-wise distribution, and weather conditions.
  - **Time Analysis**: Trends over time, hourly distributions, and severity heatmaps.
  - **Weather Analysis**: Temperature and visibility by severity, and temperature vs. visibility scatter plots.
  - **Map**: Geospatial visualization of accident locations.
  - **Advanced Plots**: Bar plots (time of day), box plots (severity by region), pair plots, scatter plots, and correlation heatmaps.

---

## 🛠️ Technology Stack

- **Python 3**: Core programming language.
- **Pandas, NumPy**: Data manipulation and preprocessing.
- **Dash, Dash Bootstrap Components**: Web application framework and dark theme styling.
- **Plotly**: Interactive visualizations.
- **External Stylesheets**: Custom CSS for enhanced UI (e.g., dark theme).

---

## 📂 Installation and Setup

### Prerequisites
- Python 3.8 or higher
- Git (for cloning the repository)
- A modern web browser (e.g., Chrome, Firefox)

### Steps
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/EhsanSamy/US-Accidents-Dashboard.git
   cd US-Accidents-Dashboard
   ```

2. **Install Dependencies**:
   ```bash 
   pip install -r requirements.txt
   ```

3. **Prepare the Dataset**:
   - Unzip the `US_Accidents_Sampled_data.zip` file into the project root directory.
   - Ensure that the extracted file is named `US_Accidents_Sampled_data.csv`.
   - Alternatively, update the `CSV_PATH` variable in `app.py` to point to the dataset location.

4. **Run the Application**:
   ```bash
   python app.py
   ```
   - The dashboard will be available at `http://127.0.0.1:7050/` (or the port specified in the `PORT` variable).

5. **Interact with the Dashboard**:
   - Use the filter panel to refine data by date, location, severity, weather, or road features.
   - Navigate through tabs to explore different visualizations.
   - Click "Reset filters" to revert to the default view.

---

## 📊 Dataset Information

- **Source**: [US-Accidents Dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)
- **Sample Used**: ~250,000 records from 2022–2023, sampled from ~7.7 million records for performance.
- **Key Columns**:
  - **Time**: `Start_Time`, `End_Time`, `Duration` (derived).
  - **Location**: `State`, `City`, `Start_Lat`, `Start_Lng`, `Distance(mi)`.
  - **Weather**: `Temperature(F)`, `Visibility(mi)`, `Wind_Speed(mph)`, `Weather_Condition`.
  - **Severity**: `Severity` (1–4).
  - **Road Features**: `Amenity`, `Bump`, `Crossing`, `Traffic_Signal`, etc.
- **Citation**:
  - Moosavi, Sobhan, et al. “A Countrywide Traffic Accident Dataset.”, 2019.
  - Moosavi, Sobhan, et al. "Accident Risk Prediction based on Heterogeneous Sparse Data: New Dataset and Insights." In proceedings of the 27th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems, ACM, 2019.
- **License**: Creative Commons Attribution-Noncommercial-ShareAlike (CC BY-NC-SA 4.0).

---

## 📈 Insights from the Dashboard

- **Peak Hours**: Accidents peak between **12 PM and 6 PM**, with the highest frequency at **3 PM**.
- **Day of Week**: Weekdays see more accidents than weekends.
- **Weather Impact**: Rainy and foggy conditions correlate with higher severity accidents.
- **Geographic Trends**: California, Florida, and Texas have the highest accident counts.
- **Severity**: Most accidents are at **severity level 2**; severe cases (level 4) often occur in poor weather or low visibility.

---

## ✨ Future Improvements

- **Predictive Modeling**: Integrate machine learning models (e.g., Random Forest, XGBoost) for accident prediction.
- **Model Optimization**: Implement hyperparameter tuning and cross-validation for robust performance.
- **Additional Visualizations**: Add 3D scatter plots or clustering analysis.
- **Real-Time Data**: Explore integration with real-time traffic data APIs.

---

## 📌 Why This Project?

Manually analyzing millions of accident records is **complex and time-consuming**. This dashboard automates the process, offering an **interactive, user-friendly interface** to explore accident trends, identify hotspots, and understand contributing factors like weather and road conditions, supporting data-driven decision-making for traffic safety.

---

## 🔗 Connect with Me

- 💼 [LinkedIn](https://www.linkedin.com/in/ehsan-samy/)
- 📧 [Gmail](mailto:ehsansamy9@gmail.com)
- 🗃️ [GitHub](https://github.com/EhsanSamy)
