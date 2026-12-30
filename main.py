# Stock Data Dashboard Application
# Author: Mariya Sha @ Python Simplified

# GUI imports
import taipy as tp
import taipy.gui.builder as tgb
from taipy.gui import Icon
from taipy import Config
# machine learning imports
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from tensorflow.keras import models
from tensorflow.keras import layers
# data imports
import datetime
import numpy as np
import plotly.graph_objects as go
import os
if os.system("nvidia-smi") == 0:
    # if GPU is compatible - install cuDF Pandas
    import cudf.pandas
    cudf.pandas.install()
    # otherwise - use Pandas on CPU
import pandas as pd
from fetch_data import ensure_data

###################################
# GLOBAL VARIABLES
###################################

# datasets (auto-download from Kaggle on first run if missing)
data_dir = ensure_data()
stock_data = pd.read_csv(data_dir / "sp500_stocks.csv").dropna()
company_data = pd.read_csv(data_dir / "sp500_companies.csv")

# keep only companies with at least 2 valid stock rows (Kaggle dataset has symbols with all-NaN rows)
symbol_counts = stock_data["Symbol"].value_counts()
valid_symbols = symbol_counts[symbol_counts >= 2].index
company_data = company_data[company_data["Symbol"].isin(valid_symbols)].copy()
stock_data = stock_data[stock_data["Symbol"].isin(company_data["Symbol"])].sort_values(
    ["Symbol", "Date"]
)

# contry names and icons [for slider]
country_names = company_data["Country"].unique().tolist()
country_names = [(i, Icon("images/flags/" + i + ".png", i)) for i in country_names]

# company names [for slider]
company_names = company_data[["Symbol", "Shortname"]
    ].sort_values("Shortname").values.tolist()

# start and finish dates
dates = [
    stock_data["Date"].min(),
    stock_data["Date"].max()
]

# initial country and company selection
if "LULU" in company_data["Symbol"].values and "Canada" in company_data["Country"].values:
    country = "Canada"
    company = ["LULU"]
else:
    country = company_data["Country"].iloc[0]
    company = [company_data.loc[company_data["Country"] == country, "Symbol"].iloc[0]]

# initial prediction values
lin_pred = 0
knn_pred = 0
rnn_pred = 0

# initial graph values
graph_data = None
figure = None

###################################
# GRAPHIC USER INTERFACE
###################################

# create web page
with tgb.Page() as page:
    # create horizontal group of elements
    # aligned to the center
    with tgb.part("text-center"):
        tgb.image("images/icons/logo.png", width="10vw")
        tgb.text(
            "# S&P 500 Stock Value Over Time",
            mode="md"
            )
        # create date range selector
        tgb.date_range(
            "{dates}",
            label_start="Start Date",
            label_end="End Date"
            )
        # create vertical group of 2 elements
        # taking 20% and 80% of the view poer
        with tgb.layout("20 80"):
            tgb.selector(
                label="country",
                class_name="fullwidth",
                value="{country}",
                lov="{country_names}",
                dropdown=True,
                value_by_id=True
                )
            tgb.selector(
                label="company",
                class_name="fullwidth",
                value="{company}",
                lov="{company_names}",
                dropdown=True,
                value_by_id=True,
                multiple=True
                )
        # create chart
        tgb.chart(figure="{figure}")
        # vertical group of 8 elements
        with tgb.part("text-left"):
            with tgb.layout("4 72 4 4 4 4 4 4"):
                # company name and symbol
                tgb.image(
                    "images/icons/id-card.png",
                    width="3vw"
                    )
                tgb.text("{company[-1]} | {company_data['Shortname'][company_data['Symbol'] == company[-1]].values[0]}", mode="md")
                # linear regression prediction
                tgb.image(
                    "images/icons/lin.png",
                    width="3vw"
                    )
                tgb.text("{lin_pred}", mode="md")
                # KNN prediction
                tgb.image(
                    "images/icons/knn.png",
                    width="3vw"
                    )
                tgb.text("{knn_pred}", mode="md")
                # RNN prediction
                tgb.image(
                    "images/icons/rnn.png",
                    width="3vw"
                    )
                tgb.text("{rnn_pred}", mode="md")
                
###################################
# FUNCTIONS
###################################

def build_company_names(country):
    """
    filter companies by their country of origin
    
    - input country: string with country name
    - output company_names: list of company names from the input country
    """
    company_names = company_data[["Symbol", "Shortname"]][
        company_data["Country"] == country
    ].sort_values("Shortname").values.tolist()
    
    return company_names

def build_graph_data(dates, company):
    """
    filter global stock data by dates and companies
    
    - input dates: list with a start date and a finish date
    - input company: list of company symbols
    
    - output graph_data: numpy array of stock values
      for each symbol within the date range
    """
    temp_data = stock_data[["Date", "Adj Close", "Symbol"]][
        # filter by symbols and dates
        stock_data["Symbol"].isin(company) &
        (stock_data["Date"] > str(dates[0])) &
        (stock_data["Date"] < str(dates[1]))
    ]

    if temp_data.empty:
        return pd.DataFrame(columns=["Date", *company])

    # pivot by date so symbols with different trading date ranges align cleanly
    graph_data = (
        temp_data.pivot_table(
            index="Date",
            columns="Symbol",
            values="Adj Close",
            aggfunc="last",
        )
        .reindex(columns=company)
        .reset_index()
    )

    return graph_data

def display_graph(graph_data):
    """
    draw stock value graphs
    - input graph_data: numpy array of stock values to plot
    - output figure: plotly Figure with visuallized graph_data
    """
    figure = go.Figure()
    # fetch symbols from column names
    symbols = graph_data.columns[1:]
    
    # draw historic data for each symbol
    for i in symbols:
        figure.add_trace(go.Scatter(
            x=graph_data["Date"],
            y=graph_data[i],
            name=i,
            showlegend=True
            ))
        
    # add titles
    figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Stock Value"
        )
    
    return figure

def split_data(stock_data, dates, symbol):
    """
    arrange data for training and prediction
    
    - input stock_data: Pandas dataframe from global variable
    - input dates: list with a start date and a finish date
    - input symbol: string that represents a company symbol
    
    - output features: numpy array
    - output targets: numpy array
    - output eval_features: numpy array
    """
    temp_data = stock_data[
        # filter dates and symbol
        (stock_data["Symbol"] == symbol) &
        (stock_data["Date"] > str(dates[0])) &
        (stock_data["Date"] < str(dates[1]))
    ].drop(["Date", "Symbol"], axis=1).dropna()

    if len(temp_data) < 2:
        return None, None, None

    values = temp_data.to_numpy(dtype=float, copy=True)
    # fetch evaluation sample
    eval_features = values[-1].reshape(1, -1)
    # fetch features and targets
    features = values[:-1]
    targets = temp_data["Adj Close"].shift(-1).to_numpy(dtype=float)[:-1]

    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    # normalize features
    features -= mean
    features /= std
    # normalize evaluation sample
    eval_features -= mean
    eval_features /= std

    return features, targets, eval_features

def get_lin(dates, company):
    """
    obtain prediction with Linear Regression
    
    - input dates: list with a start date and a finish date
    - input company: list of company symbols
    
    - output: floating point prediciton
    """
    if not company:
        return "N/A"
    x, y, eval_x = split_data(stock_data, dates, company[-1])
    if x is None:
        return "N/A"

    lin_model.fit(x, y)
    lin_pred = lin_model.predict(eval_x)

    return round(float(lin_pred[0]), 3)

def get_knn(dates, company):
    """
    obtain prediction with K Nearest Neighbors
    
    - input dates: list with a start date and a finish date
    - input company: list of company symbols
    
    - output: floating point prediciton
    """
    if not company:
        return "N/A"
    x, y, eval_x = split_data(stock_data, dates, company[-1])
    if x is None:
        return "N/A"

    knn_model.n_neighbors = min(5, len(x))
    knn_model.fit(x, y)
    knn_pred = knn_model.predict(eval_x)

    return round(float(knn_pred[0]), 3)

def get_rnn(dates, company):
    """
    obtain prediction with RNN
    
    - input dates: list with a start date and a finish date
    - input company: list of company symbols
    
    - output: floating point prediciton
    """
    if not company:
        return "N/A"
    x, y, eval_x = split_data(stock_data, dates, company[-1])
    if x is None:
        return "N/A"

    rnn_model.fit(x, y, batch_size=32, epochs=10, verbose=0)
    rnn_pred = rnn_model.predict(eval_x)

    return round(float(rnn_pred[0][0]), 3)

###################################
# BACKEND
###################################

# configure data nodes
country_cfg = Config.configure_data_node(
    id="country"
)
company_names_cfg = Config.configure_data_node(
    id="company_names"
)
dates_cfg = Config.configure_data_node(
    id="dates"
)
company_cfg = Config.configure_data_node(
    id="company"
)
graph_data_cfg = Config.configure_data_node(
    id="graph_data"
)
lin_pred_cfg = Config.configure_data_node(
    id="lin_pred"
)
knn_pred_cfg = Config.configure_data_node(
    id="knn_pred"
)
rnn_pred_cfg = Config.configure_data_node(
    id="rnn_pred"
)

# configure tasks
get_lin_cfg = Config.configure_task(
    input = [dates_cfg, company_cfg],
    output = lin_pred_cfg,
    function = get_lin,
    id = "get_lin",
    skippable = True
    )

get_knn_cfg = Config.configure_task(
    input = [dates_cfg, company_cfg],
    output = knn_pred_cfg,
    function = get_knn,
    id = "get_knn",
    skippable = True
    )

get_rnn_cfg = Config.configure_task(
    input = [dates_cfg, company_cfg],
    output = rnn_pred_cfg,
    function = get_rnn,
    id = "get_rnn",
    skippable = True
    )

build_graph_data_cfg = Config.configure_task(
    input = [dates_cfg, company_cfg],
    output = graph_data_cfg,
    function = build_graph_data,
    id = "build_graph_data",
    skippable = True
    )

build_company_names_cfg = Config.configure_task(
    input = country_cfg,
    output = company_names_cfg,
    function = build_company_names,
    id = "build_company_names",
    skippable = True
    )

# configure scenario
scenario_cfg = Config.configure_scenario(
    task_configs = [
        build_company_names_cfg, 
        build_graph_data_cfg,
        get_lin_cfg,
        get_knn_cfg,
        get_rnn_cfg
    ],
    id="scenario"
    )

def on_init(state):
    """
    built-in Taipy function that runs once
    when the application first loads
    """
    # write inputs to scenario
    state.scenario.country.write(state.country)
    state.scenario.dates.write(state.dates)
    state.scenario.company.write(state.company)
    # update scenario
    state.scenario.submit(wait=True)
    # fetch updated outputs
    state.graph_data = state.scenario.graph_data.read()
    state.company_names = state.scenario.company_names.read()
    state.lin_pred = state.scenario.lin_pred.read()
    state.knn_pred = state.scenario.knn_pred.read()
    state.rnn_pred = state.scenario.rnn_pred.read()

def on_change(state, name, value):
    """
    built-in Taipy function that runs every time
    a GUI variable is changed by user
    """
    if name == "country":
        print(name, "was modified", value)
        # update scenario with new country selection
        state.scenario.country.write(state.country)
        state.scenario.submit(wait=True)
        state.company_names = state.scenario.company_names.read()
    
    if name == "company" or name == "dates":
        print(name, "was modified", value)
        # update scenario with new company or dates selection
        state.scenario.dates.write(state.dates)
        state.scenario.company.write(state.company)
        state.scenario.submit(wait=True)
        state.graph_data = state.scenario.graph_data.read()
        state.lin_pred = state.scenario.lin_pred.read()
        state.knn_pred = state.scenario.knn_pred.read()
        state.rnn_pred = state.scenario.rnn_pred.read()
    
    if name == "graph_data":
        # display updated graph data
        state.figure = display_graph(state.graph_data)

def build_RNN(n_features):
    """
    create a Recurrent Neural Network
    - input n_fratures: integer with the number of features within x and eval_x
    - output model: RNN Tensorflow model
    """
    model = models.Sequential()
    model.add(layers.Dense(64, activation = 'relu', input_shape=(n_features, )))
    model.add(layers.Dense(64, activation = 'relu'))
    model.add(layers.Dense(1, activation = 'linear'))
    model.compile(optimizer = 'rmsprop', loss = 'mse', metrics = ['mae'])
    return model

if __name__ == "__main__":
    # create machine learning models
    lin_model = LinearRegression()
    knn_model = KNeighborsRegressor()
    rnn_model = build_RNN(6)
    # run Taipy orchestrator to manage scenarios
    tp.Orchestrator().run()
    # intialize scenario
    scenario = tp.create_scenario(scenario_cfg)
    # initialize GUI and display page
    gui = tp.Gui(page)
    # run application
    gui.run(
        title = "Data Sceince Dashboard",
        host = os.getenv("TAIPY_HOST", "127.0.0.1"),
        port = int(os.getenv("TAIPY_PORT", "5000")),
        # automatically reload app when main.py is saved
        use_reloader = True
        )
