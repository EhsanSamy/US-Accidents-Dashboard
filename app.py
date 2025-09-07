# ---------- import libraries ----------
import numpy as np
import pandas as pd
import dash
from dash import dcc, html
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output
import plotly.express as px
from datetime import datetime
import os

# ---------- config ----------
CSV_PATH =r'US_Accidents_Sampled_data.csv'
PORT = 7050

# ---------- dark theme ----------
colors = {
    "background": "#0f0f0f",
    "panel": "#151515",
    "text": "#DCEFFB",
    "accent": "#636EFA",
    "highlight": "#2A3F5F"
}

external_stylesheets = ["https://codepen.io/chriddyp/pen/bWLwgP.css"]

# ---------- Data Loading and Preprocessing ----------
# Load the data
try:
    df = pd.read_csv(CSV_PATH)
except FileNotFoundError:
    print(f"Error: CSV file not found at {CSV_PATH}. Please check the path.")
    # Fallback to an empty DataFrame or exit
    df = pd.DataFrame() 

if not df.empty:
    # EDA (Exploratory Data Analysis)
    print("first 5 row",df.head())
    print("************************************")

    print("last 5 rows",df.tail())
    print("************************************")

    print(df.info())
    print("************************************")

    print("statistical properties: ",df.describe())
    print("************************************")

    print("size of data: ", df.shape)
    print("************************************")
    print("type of data: ", df.dtypes)
    print("************************************")
    print(df.isnull().sum())
    print("************************************")
    print(df.duplicated().sum())

    # Convert 'Start_Time' and 'End_Time' to datetime
    df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
    df['End_Time'] = pd.to_datetime(df['End_Time'], errors='coerce')

    df['Duration'] = (df['End_Time'] - df['Start_Time']).dt.total_seconds()

    df['Day_of_Week'] = df['Start_Time'].dt.day_name()
    df['Month'] = df['Start_Time'].dt.month
    df['Year'] = df['Start_Time'].dt.year

    # Drop columns End-lat and End-lon
    df.drop(columns=['End_Lat', 'End_Lng', 'Precipitation(in)'], inplace=True, errors='ignore') 

    # Impute missing numerical values
    columns_to_impute = [
        'Distance(mi)',
        'Temperature(F)',
        'Wind_Chill(F)',
        'Humidity(%)',
        'Pressure(in)',
        'Visibility(mi)'
    ]
    existing_columns = [col for col in columns_to_impute if col in df.columns]
    if existing_columns:
        column_means = df[existing_columns].mean()
        df[existing_columns] = df[existing_columns].fillna(column_means)

    # Handle Wind_Speed(mph) zeros
    if 'Wind_Speed(mph)' in df.columns:
        non_zero_median = df.loc[df['Wind_Speed(mph)'] != 0, 'Wind_Speed(mph)'].median()
        df.loc[df['Wind_Speed(mph)'] == 0, 'Wind_Speed(mph)'] = non_zero_median

    # Time-Based Features
    def time_of_day(hour):
        if 5 <= hour < 12:
            return "Morning"
        elif 12 <= hour < 17:
            return "Afternoon"
        elif 17 <= hour < 21:
            return "Evening"
        else:
            return "Night"

    if 'Start_Time' in df.columns:
        df['hour'] = df['Start_Time'].dt.hour
        df['day_of_week'] = df['Start_Time'].dt.dayofweek
        df['time_of_day'] = df['hour'].apply(time_of_day)
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    # Weather Condition Features
    def categorize_weather(condition):
        if pd.isna(condition):
            return 'Unknown'
        condition = str(condition).lower() 
        if 'rain' in condition or 'shower' in condition:
            return 'Rainy'
        elif 'snow' in condition or 'ice' in condition or 'sleet' in condition:
            return 'Snowy'
        elif 'fog' in condition or 'haze' in condition or 'mist' in condition:
            return 'Foggy'
        elif 'cloud' in condition:
            return 'Cloudy'
        elif 'clear' in condition or 'fair' in condition:
            return 'Clear'
        elif 'wind' in condition:
            return 'Windy'
        else:
            return 'Other'

    if 'Weather_Condition' in df.columns:
        df['weather_category'] = df['Weather_Condition'].apply(categorize_weather)

    # Location-Based Features
    if 'Distance(mi)' in df.columns:
        df['distance_km'] = df['Distance(mi)'] * 1.60934

    def get_region(state):
        northeast = ['CT', 'ME', 'MA', 'NH', 'RI', 'VT', 'NJ', 'NY', 'PA']
        midwest = ['IL', 'IN', 'MI', 'OH', 'WI', 'IA', 'KS', 'MN', 'MO', 'NE', 'ND', 'SD']
        south = ['DE', 'FL', 'GA', 'MD', 'NC', 'SC', 'VA', 'DC', 'WV', 'AL', 'KY', 'MS', 'TN', 'AR', 'LA', 'OK', 'TX']
        west = ['AZ', 'CO', 'ID', 'MT', 'NV', 'NM', 'UT', 'WY', 'AK', 'CA', 'HI', 'OR', 'WA']

        if state in northeast:
            return 'Northeast'
        elif state in midwest:
            return 'Midwest'
        elif state in south:
            return 'South'
        elif state in west:
            return 'West'
        else:
            return 'Unknown'

    if 'State' in df.columns:
        df['region'] = df['State'].apply(get_region)

    # Road Condition Features
    road_features = ['Amenity', 'Bump', 'Crossing', 'Give_Way', 'Junction',
                    'No_Exit', 'Railway', 'Roundabout', 'Station', 'Stop',
                    'Traffic_Calming', 'Traffic_Signal', 'Turning_Loop']
    existing_road_features = [f for f in road_features if f in df.columns]

    for feature in existing_road_features:
        df[f'has_{feature.lower()}'] = df[feature].astype(int)

    if existing_road_features:
        df['road_feature_count'] = df[existing_road_features].sum(axis=1)
    else:
        df['road_feature_count'] = 0 

    # Severity Features
    def categorize_severity(severity):
        if severity == 1:
            return 'Low'
        elif severity == 2:
            return 'Medium'
        elif severity == 3:
            return 'High'
        else:
            return 'Very High'

    if 'Severity' in df.columns:
        df['severity_category'] = df['Severity'].apply(categorize_severity)
        if 'weather_category' in df.columns:
            df['weather_severity'] = df['weather_category'] + '_' + df['severity_category']

    # Temporal Aggregation Features
    if 'hour' in df.columns:
        accidents_per_hour = df.groupby('hour').size().reset_index(name='accidents_per_hour')
        df = df.merge(accidents_per_hour, on='hour', how='left')

        severity_by_hour = df.groupby('hour')['Severity'].mean().reset_index(name='avg_severity_by_hour')
        df = df.merge(severity_by_hour, on='hour', how='left')

    # Prepare df for Dash 
    df_dash = df.copy() 

    # Strip column names 
    df_dash.columns = [c.strip() for c in df_dash.columns]

    # Parse datetimes 
    for c in ["Start_Time", "End_Time", "Weather_Timestamp"]:
        if c in df_dash.columns:
            df_dash[c] = pd.to_datetime(df_dash[c], errors="coerce")

    # Numeric conversions 
    num_cols_dash = ["Distance(mi)", "Temperature(F)", "Wind_Speed(mph)", "Visibility(mi)", "Humidity(%)", "Pressure(in)"]
    for c in num_cols_dash:
        if c in df_dash.columns:
            df_dash[c] = pd.to_numeric(df_dash[c], errors="coerce")

    # Boolean flag normalization 
    bool_cols_dash = ['Amenity', 'Bump', 'Crossing', 'Give_Way', 'Junction', 'No_Exit', 'Railway',
                        'Roundabout', 'Station', 'Stop', 'Traffic_Calming', 'Traffic_Signal', 'Turning_Loop']
    for c in bool_cols_dash:
        if c in df_dash.columns:
            df_dash[c] = df_dash[c].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype("int64")

    # Create helper columns for Dash 
    if "Start_Time" in df_dash.columns:
        df_dash["date"] = df_dash["Start_Time"].dt.date
        df_dash["hour"] = df_dash["Start_Time"].dt.hour
        df_dash["month"] = df_dash["Start_Time"].dt.to_period("M").astype(str)
    else:
        df_dash["date"] = pd.NaT
        df_dash["hour"] = np.nan
        df_dash["month"] = np.nan

    # Severity normalization to string for plotting if numeric
    if "Severity" in df_dash.columns:
        df_dash["Severity_str"] = df_dash["Severity"].astype(str)
    else:
        df_dash["Severity_str"] = "N/A"

    # Trim Weather_Condition text
    if "Weather_Condition" in df_dash.columns:
        df_dash["Weather_Condition"] = df_dash["Weather_Condition"].astype(str).str.strip().replace({"nan": None})

    # Keep a small sample column for map sampling performance
    df_dash["_map_sample_flag"] = False
    try:
        if "Start_Lat" in df_dash.columns and "Start_Lng" in df_dash.columns:
            sample_n = min(2000, len(df_dash))
            if sample_n > 0:
                df_dash.loc[df_dash.sample(n=sample_n, random_state=1).index, "_map_sample_flag"] = True
    except Exception:
        pass
else:
    # Handle case where df is empty (e.g., CSV not found)
    df_dash = pd.DataFrame(columns=['ID', 'Source', 'Severity', 'Start_Time', 'End_Time', 'Start_Lat',
                                    'Start_Lng', 'Distance(mi)', 'Description', 'Street', 'City', 'State',
                                    'Weather_Condition', 'Temperature(F)', 'Wind_Speed(mph)', 'Visibility(mi)',
                                    'Humidity(%)', 'Pressure(in)', 'hour', 'day_of_week', 'time_of_day',
                                    'is_weekend', 'weather_category', 'distance_km', 'region', 'road_feature_count',
                                    'severity_category', 'weather_severity', 'accidents_per_hour', 'avg_severity_by_hour',
                                    'date', 'month', 'Severity_str', '_map_sample_flag'])

# Create The main dataframe for Dash
df = df_dash.copy() 

# -------------------- Dash App Setup --------------------

# ---------- small helpers ----------
def options_from(series):
    if series is None:
        return []
    vals = sorted(pd.Series(series).dropna().unique())
    return [{"label": str(v), "value": v} for v in vals]

def safe_update_layout(fig):
    try:
        return fig.update_layout(plot_bgcolor=colors["panel"], paper_bgcolor=colors["panel"], font_color=colors["text"])
    except Exception:
        return fig

# ---------- app ----------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
server = app.server

# ---------- layout ----------
app.layout = html.Div(
    style={
        "backgroundColor": colors["background"],
        "color": colors["text"],
        "minHeight": "100vh",
        "margin": "0",
        "padding": "0",
        "boxSizing": "border-box"
    },
    children=[
        # Header
        html.Div(
            [html.H1("US Accidents Dashboard", style={"text-align": "center"})],
            style={"padding": "14px", "borderBottom": f"1px solid {colors['highlight']}", "marginBottom": "8px"}
        ),

        # Info bar (KPIs)
        html.Div(
            id="info-bar",
            style={
                "display": "flex",
                "gap": "12px",
                "padding": "12px",
                "backgroundColor": colors["panel"],
                "borderRadius": "6px",
                "margin": "10px"
            }
        ),

        # Main row
        html.Div(
            style={
                "display": "flex",
                "flexDirection": "row",
                "alignItems": "flex-start",
                "gap": "16px",
                "margin": "10px"
            },
            children=[
                # Filters column
                html.Div(
                    style={
                        "flex": "0 0 300px",
                        "padding": "14px",
                        "backgroundColor": colors["panel"],
                        "borderRadius": "6px"
                    },
                    children=[
                        html.H3("Filters", style={"borderBottom": f"1px solid {colors['highlight']}", "paddingBottom": "8px"}),

                        html.Label("Date range"),
                        dcc.DatePickerRange(
                            id="date-range",
                            min_date_allowed=(df["Start_Time"].min().date() if "Start_Time" in df.columns and not df["Start_Time"].isna().all() else None),
                            max_date_allowed=(df["Start_Time"].max().date() if "Start_Time" in df.columns and not df["Start_Time"].isna().all() else None),
                            start_date=(df["Start_Time"].min().date() if "Start_Time" in df.columns and not df["Start_Time"].isna().all() else None),
                            end_date=(df["Start_Time"].max().date() if "Start_Time" in df.columns and not df["Start_Time"].isna().all() else None),
                            display_format="YYYY-MM-DD",
                            style={"width": "100%"}
                        ),

                        html.Br(), html.Br(),

                        html.Label("State"),
                        dcc.Dropdown(id="state-filter", options=options_from(df.get("State")), multi=True, placeholder="State"),

                        html.Br(),
                        html.Label("City"),
                        dcc.Dropdown(id="city-filter", options=options_from(df.get("City")), multi=True, placeholder="City"),

                        html.Br(),
                        html.Label("Severity"),
                        dcc.Dropdown(id="severity-filter", options=options_from(df.get("Severity")), multi=True, placeholder="Severity"),

                        html.Br(),
                        html.Label("Weather Condition"),
                        dcc.Dropdown(id="weather-filter", options=options_from(df.get("Weather_Condition")), multi=True, placeholder="Weather"),

                        html.Br(),
                        html.Label("Distance (mi)"),
                        dcc.RangeSlider(
                            id="distance-slider",
                            min=float(df["Distance(mi)"].min()) if "Distance(mi)" in df.columns and not df["Distance(mi)"].isna().all() else 0.0,
                            max=float(df["Distance(mi)"].max()) if "Distance(mi)" in df.columns and not df["Distance(mi)"].isna().all() else 100.0,
                            step=0.1,
                            value=[
                                float(df["Distance(mi)"].min()) if "Distance(mi)" in df.columns and not df["Distance(mi)"].isna().all() else 0.0,
                                float(df["Distance(mi)"].max()) if "Distance(mi)" in df.columns and not df["Distance(mi)"].isna().all() else 100.0
                            ],
                            tooltip={"placement": "bottom"}
                        ),

                        html.Br(),
                        html.Label("Boolean flags"),
                        dcc.Checklist(
                            id="bool-flags",
                            options=[{"label": c, "value": c} for c in ['Amenity', 'Bump', 'Crossing', 'Traffic_Signal'] if c in df.columns],
                            value=[],
                            labelStyle={"display": "block"}
                        ),

                        html.Br(),
                        html.Button(
                            "Reset filters",
                            id="reset-filters",
                            n_clicks=0,
                            style={"width": "100%", "backgroundColor": colors["accent"], "color": "#fff"}
                        )
                    ]
                ),

                # Charts/Tabs column
                html.Div(
                    style={
                        "flex": "1",
                        "padding": "14px",
                        "backgroundColor": colors["panel"],
                        "borderRadius": "6px"
                    },
                    children=[
                        dcc.Tabs(
                            id="tabs",
                            value="overview",
                            children=[
                                dcc.Tab(label="Overview", value="overview", style={"backgroundColor": colors["panel"]}),
                                dcc.Tab(label="Time Analysis", value="time", style={"backgroundColor": colors["panel"]}),
                                dcc.Tab(label="Weather Analysis", value="weather", style={"backgroundColor": colors["panel"]}),
                                dcc.Tab(label="Map", value="map", style={"backgroundColor": colors["panel"]}),
                                dcc.Tab(label="Advanced Plots", value="advanced_plots", style={"backgroundColor": colors["panel"]}),
                            ],
                            colors={"border": colors["highlight"], "primary": colors["accent"], "background": colors["panel"]}
                        ),
                        html.Div(id="tabs-content", style={"padding": "14px"})
                    ]
                )
            ]
        )
    ]
)

# ---------- filtering logic ----------
def apply_filters(dframe, state_vals, city_vals, severity_vals, weather_vals, start_date, end_date, distance_range, bool_flags):
    dff = dframe.copy()
    if state_vals:
        dff = dff[dff["State"].isin(state_vals)]
    if city_vals:
        dff = dff[dff["City"].isin(city_vals)]
    if severity_vals:
        dff = dff[dff["Severity"].isin(severity_vals)]
    if weather_vals:
        dff = dff[dff["Weather_Condition"].isin(weather_vals)]
    if start_date and end_date and "Start_Time" in dff.columns:
        s = pd.to_datetime(start_date)
        e = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        dff = dff[(dff["Start_Time"] >= s) & (dff["Start_Time"] <= e)]
    if distance_range and "Distance(mi)" in dff.columns:
        dff = dff[(dff["Distance(mi)"] >= distance_range[0]) & (dff["Distance(mi)"] <= distance_range[1])]
    if bool_flags:
        for f in bool_flags:
            if f in dff.columns:
                dff = dff[dff[f] == 1]
    return dff

# ---------- KPIs ----------
@app.callback(
    Output("info-bar", "children"),
    [Input("state-filter", "value"),
    Input("city-filter", "value"),
    Input("severity-filter", "value"),
    Input("weather-filter", "value"),
    Input("date-range", "start_date"),
    Input("date-range", "end_date"),
    Input("distance-slider", "value"),
    Input("bool-flags", "value")]
)
def update_kpis(states, cities, severities, weathers, start_date, end_date, distance_range, bool_flags):
    dff = apply_filters(df, states, cities, severities, weathers, start_date, end_date, distance_range, bool_flags)
    total = len(dff)
    most_common_sev = dff["Severity"].mode().iloc[0] if ("Severity" in dff.columns and not dff["Severity"].dropna().empty) else "N/A"
    avg_distance = f"{dff['Distance(mi)'].mean():.2f} mi" if "Distance(mi)" in dff.columns and not dff.empty else "N/A"
    avg_temp = f"{dff['Temperature(F)'].mean():.1f} F" if "Temperature(F)" in dff.columns and not dff.empty else "N/A"

    return [
        html.Div([html.H5("Total accidents", style={"color": colors["accent"]}), html.H3(total)], style={"textAlign": "center", "flex": "1"}),
        html.Div([html.H5("Top severity", style={"color": colors["accent"]}), html.H3(most_common_sev)], style={"textAlign": "center", "flex": "1"}),
        html.Div([html.H5("Avg distance", style={"color": colors["accent"]}), html.H3(avg_distance)], style={"textAlign": "center", "flex": "1"}),
        html.Div([html.H5("Avg temp", style={"color": colors["accent"]}), html.H3(avg_temp)], style={"textAlign": "center", "flex": "1"}),
        html.Div([html.H5("Last updated", style={"color": colors["accent"]}), html.H3(datetime.now().strftime("%Y-%m-%d"))], style={"textAlign": "center", "flex": "1"})
    ]

# ---------- reset filters ----------
@app.callback(
    [Output("state-filter", "value"),
    Output("city-filter", "value"),
    Output("severity-filter", "value"),
    Output("weather-filter", "value"),
    Output("date-range", "start_date"),
    Output("date-range", "end_date"),
    Output("distance-slider", "value"),
    Output("bool-flags", "value")],
    Input("reset-filters", "n_clicks")
)
def reset_filters(n):
    start = df["Start_Time"].min().date() if "Start_Time" in df.columns and not df["Start_Time"].isna().all() else None
    end = df["Start_Time"].max().date() if "Start_Time" in df.columns and not df["Start_Time"].isna().all() else None
    dist_min = float(df["Distance(mi)"].min()) if "Distance(mi)" in df.columns and not df["Distance(mi)"].isna().all() else 0.0
    dist_max = float(df["Distance(mi)"].max()) if "Distance(mi)" in df.columns and not df["Distance(mi)"].isna().all() else 100.0
    return [None, None, None, None, start, end, [dist_min, dist_max], []]

# ---------- tabs rendering ----------
@app.callback(
    Output("tabs-content", "children"),
    [Input("tabs", "value"),
    Input("state-filter", "value"),
    Input("city-filter", "value"),
    Input("severity-filter", "value"),
    Input("weather-filter", "value"),
    Input("date-range", "start_date"),
    Input("date-range", "end_date"),
    Input("distance-slider", "value"),
    Input("bool-flags", "value")]
)
def render_tab(tab, states, cities, severities, weathers, start_date, end_date, distance_range, bool_flags):
    dff = apply_filters(df, states, cities, severities, weathers, start_date, end_date, distance_range, bool_flags)

    # Overview tab
    if tab == "overview":
        # pie: severity
        if "Severity" in dff.columns:
            sev_counts = dff["Severity"].value_counts().reset_index()
            sev_counts.columns = ["Severity", "count"]
            fig_sev = px.pie(sev_counts, names="Severity", values="count", title="Accidents by Severity")
            fig_sev = safe_update_layout(fig_sev)
        else:
            fig_sev = {}

        # bar: state (top 20)
        if "State" in dff.columns:
            st_counts = dff["State"].value_counts().reset_index().head(20)
            st_counts.columns = ["State", "count"]
            fig_state = px.bar(st_counts, x="State", y="count", title="Accidents by State (top 20)")
            fig_state = safe_update_layout(fig_state)
        else:
            fig_state = {}

        # top weather
        if "Weather_Condition" in dff.columns:
            w_counts = dff["Weather_Condition"].value_counts().reset_index().head(20)
            w_counts.columns = ["Weather", "count"]
            fig_weather = px.bar(w_counts, x="Weather", y="count", title="Top Weather Conditions")
            fig_weather = safe_update_layout(fig_weather)
        else:
            fig_weather = {}

        return html.Div([
            html.Div([
                html.Div(dcc.Graph(figure=fig_sev) if fig_sev else html.Div("No severity data", style={"color": colors["text"]}), className="six columns"),
                html.Div(dcc.Graph(figure=fig_state) if fig_state else html.Div("No state data", style={"color": colors["text"]}), className="six columns"),
            ], className="row"),
            html.Div(dcc.Graph(figure=fig_weather) if fig_weather else html.Div("No weather data", style={"color": colors["text"]}))
        ])

    # Time analysis tab
    if tab == "time":
        if "date" in dff.columns and not dff["date"].isna().all():
            ts = dff.groupby("date").size().reset_index(name="count")
            fig_ts = px.line(ts, x="date", y="count", title="Accidents over Time")
            fig_ts = safe_update_layout(fig_ts)
        else:
            fig_ts = {}

        if "hour" in dff.columns and "Severity_str" in dff.columns:
            # heatmap hour vs severity counts
            heat = dff.groupby(["hour", "Severity_str"]).size().reset_index(name="count")
            if not heat.empty:
                heat_pivot = heat.pivot(index="Severity_str", columns="hour", values="count").fillna(0)
                fig_hour = px.imshow(heat_pivot, aspect="auto", labels=dict(x="Hour of day", y="Severity", color="count"), title="Hour vs Severity heatmap")
                fig_hour = safe_update_layout(fig_hour)
            else:
                fig_hour = {}
        else:
            fig_hour = {}

        # Hourly Distribution of Accidents (Line Plot)
        fig_hourly_dist = {}
        if 'hour' in dff.columns and not dff['hour'].isna().all():
            hourly_counts_df = dff['hour'].value_counts().sort_index().reset_index(name='count')
            hourly_counts_df.columns = ['hour', 'count']
            fig_hourly_dist = px.line(
                hourly_counts_df,
                x='hour',
                y='count',
                title="Hourly Distribution of Accidents",
                markers=True,
                line_shape="linear"
            )
            fig_hourly_dist.add_vrect(x0=12, x1=18, fillcolor="gold", opacity=0.2, layer="below", line_width=0, annotation_text="Peak Period (12pm-6pm)", annotation_position="top left")
            fig_hourly_dist.add_vline(x=15, line_dash="dash", line_color="red", annotation_text="Peak Hour (3pm)", annotation_position="top right")
            fig_hourly_dist.update_traces(marker=dict(size=8, color='steelblue'), line=dict(width=2.5, color='steelblue'))
            fig_hourly_dist.update_xaxes(tickmode='linear', dtick=1)
            fig_hourly_dist = safe_update_layout(fig_hourly_dist)


        return html.Div([
            dcc.Graph(figure=fig_ts) if fig_ts else html.Div("No time series data", style={"color": colors["text"]}),
            dcc.Graph(figure=fig_hour) if fig_hour else html.Div("No hourly heatmap data", style={"color": colors["text"]}),
            dcc.Graph(figure=fig_hourly_dist) if fig_hourly_dist else html.Div("No hourly distribution data", style={"color": colors["text"]})
        ])

    # Weather analysis tab
    if tab == "weather":
        if dff.empty:
            return html.Div("No weather data available", style={"color": colors["text"]})
        figs = []
        if "Severity_str" in dff.columns and "Temperature(F)" in dff.columns and not dff["Temperature(F)"].dropna().empty:
            fig_temp = px.box(dff, x="Severity_str", y="Temperature(F)", title="Temperature by Severity")
            figs.append(safe_update_layout(fig_temp))
        if "Severity_str" in dff.columns and "Visibility(mi)" in dff.columns and not dff["Visibility(mi)"].dropna().empty:
            fig_vis = px.box(dff, x="Severity_str", y="Visibility(mi)", title="Visibility by Severity")
            figs.append(safe_update_layout(fig_vis))
        if "Temperature(F)" in dff.columns and "Visibility(mi)" in dff.columns and not dff["Temperature(F)"].dropna().empty and not dff["Visibility(mi)"].dropna().empty:
            try:
                fig_scatter = px.scatter(dff, x="Temperature(F)", y="Visibility(mi)", title="Temperature vs Visibility", trendline="ols")
                figs.append(safe_update_layout(fig_scatter))
            except Exception:
                # fallback without trendline if error
                fig_scatter = px.scatter(dff, x="Temperature(F)", y="Visibility(mi)", title="Temperature vs Visibility")
                figs.append(safe_update_layout(fig_scatter))
        if not figs:
            return html.Div("No weather data available", style={"color": colors["text"]})
        return html.Div([dcc.Graph(figure=f) for f in figs])

    # Map tab
    if tab == "map":
        if "Start_Lat" in dff.columns and "Start_Lng" in dff.columns:
            map_df = dff[dff["_map_sample_flag"] == True] if "_map_sample_flag" in dff.columns and dff["_map_sample_flag"].any() else dff
            # choose hover fields if present
            hovercols = [c for c in ["Start_Time", "City", "State", "Weather_Condition", "Description"] if c in map_df.columns]
            fig_map = px.scatter_map( # Changed to scatter_map
                map_df,
                lat="Start_Lat",
                lon="Start_Lng",
                color="Severity_str" if "Severity_str" in map_df.columns else None,
                hover_data=hovercols if hovercols else None,
                zoom=3,
                height=700,
                title="Accident Locations"
            )
            fig_map.update_layout(map_style="open-street-map") # Changed to map_style
            fig_map = safe_update_layout(fig_map)
            return dcc.Graph(figure=fig_map)
        return html.Div("No location data available", style={"color": colors["text"]})

    # Advanced Plots tab (New)
    if tab == "advanced_plots":
        plots = []

        # Accidents by Time of Day
        if 'time_of_day' in dff.columns and not dff['time_of_day'].isna().all():
            time_of_day_counts = dff.groupby('time_of_day').size().reset_index(name='count')
            fig_time_of_day = px.bar(
                time_of_day_counts,
                x='time_of_day',
                y='count',
                title='Accidents by Time of Day',
                category_orders={"time_of_day": ['Morning', 'Afternoon', 'Evening', 'Night']},
                color_discrete_sequence=px.colors.qualitative.Vivid
            )
            plots.append(dcc.Graph(figure=safe_update_layout(fig_time_of_day)))

        # Accident Severity by Region
        if 'region' in dff.columns and 'Severity' in dff.columns and not dff['Severity'].isna().all():
            fig_severity_region = px.box(
                dff,
                x='region',
                y='Severity',
                title='Accident Severity by Region',
                color_discrete_sequence=px.colors.qualitative.Vivid
            )
            plots.append(dcc.Graph(figure=safe_update_layout(fig_severity_region)))

        # Pair Plot
        pair_plot_features = ['hour', 'Severity', 'Temperature(F)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Distance(mi)']
        existing_pair_features = [f for f in pair_plot_features if f in dff.columns and not dff[f].isna().all()]
        if len(existing_pair_features) >= 2: # Need at least 2 columns for a pair plot
            try:
                fig_pair = px.scatter_matrix(
                    dff[existing_pair_features].dropna(),
                    dimensions=existing_pair_features,
                    title='Pair Plot of Key Accident Features',
                    height=800
                )
                fig_pair.update_traces(diagonal_visible=False, showupperhalf=False)
                fig_pair.update_layout(coloraxis_showscale=False)
                plots.append(dcc.Graph(figure=safe_update_layout(fig_pair)))
            except Exception as e:
                plots.append(html.Div(f"Error generating Pair Plot: {e}", style={"color": colors["text"]}))


        # Joint Plot (represented as scatter without trendline)
        if 'hour' in dff.columns and 'Severity' in dff.columns and not dff['hour'].isna().all() and not dff['Severity'].isna().all():
            try:
                fig_joint_scatter = px.scatter(
                    dff,
                    x='hour',
                    y='Severity',
                    # Removed: trendline='ols',
                    title='Hour vs Severity Scatter Plot', # Updated title to reflect no trendline
                    opacity=0.5 # Increased opacity for better visibility without trendline
                )
                fig_joint_scatter.update_traces(marker=dict(size=5))
                fig_joint_scatter.add_vrect(x0=12, x1=18, fillcolor="gold", opacity=0.2, layer="below", line_width=0)
                fig_joint_scatter.add_vline(x=15, line_dash="dash", line_color="red", annotation_text="Peak Hour (3pm)", annotation_position="top right")
                plots.append(dcc.Graph(figure=safe_update_layout(fig_joint_scatter)))
            except Exception as e:
                plots.append(html.Div(f"Error generating Hour vs Severity Plot: {e}", style={"color": colors["text"]}))

                html.br()
        # Correlation Heatmap
        numerical_features_corr = [
            'Severity', 'hour', 'Temperature(F)', 'Wind_Chill(F)', 'Humidity(%)',
            'Pressure(in)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Distance(mi)', 'road_feature_count'
        ]
        existing_numerical_features_corr = [col for col in numerical_features_corr if col in dff.columns and not dff[col].isna().all()]
        if len(existing_numerical_features_corr) >= 2: 
            try:
                corr_matrix = dff[existing_numerical_features_corr].corr()
                fig_corr = px.imshow(
                    corr_matrix,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale=px.colors.sequential.RdBu,
                    title='Correlation Heatmap of Accident Features'
                )
                
                fig_corr.update_xaxes(side="top")
                plots.append(dcc.Graph(figure=safe_update_layout(fig_corr)))
            except Exception as e:
                plots.append(html.Div(f"Error generating Correlation Heatmap: {e}", style={"color": colors["text"]}))


        if not plots:
            return html.Div("No advanced plot data available or insufficient data for plots.", style={"color": colors["text"]})
        return html.Div(plots)

    return html.Div("Tab not found", style={"color": colors["text"]})

# ---------- run ----------
if __name__ == "__main__":
    app.run(debug=True, port=PORT)
