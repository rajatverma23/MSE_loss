# %%
# Resource : https://www.youtube.com/watch?v=XVN3XlF-naA
import tensorflow as tf

# %%
# coda device selection
gpus = tf.config.list_physical_devices('GPU')
if gpus:
  # Restrict TensorFlow to only use the first GPU
  try:
    tf.config.set_visible_devices(gpus[1], 'GPU')
    logical_gpus = tf.config.list_logical_devices('GPU')
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
  except RuntimeError as e:
    # Visible devices must be set before GPUs have been initialized
    print(e)

# %%
# importing libraries
import yfinance as yf
from datetime import datetime
import matplotlib.pyplot as plt

# %%
# start and end time
end = datetime.now()
start = datetime(end.year - 20, end.month, end.day)

# %%
stock = 'GOOG'
google_stock_data = yf.download(stock, start, end, tz='America/New_York', valid=True)

# %% [markdown]
# ### EDA

# %%
google_stock_data.head()

# %%
google_stock_data.info()

# %%
google_stock_data.describe()

# %%
google_stock_data.isna().sum()

# %%
# Assume : Adj Close is a more accurate metric for closing stock price
def plot_graph(values, column_name, figsize = (15, 5)):
    plt.figure(figsize = figsize)
    values.plot()
    plt.xlabel('Years')
    plt.ylabel(column_name)
    plt.title(f'"{column_name}" for Google stock price vs Years')
    path = column_name + r' for Google stock price vs Years'
    plt.savefig(path)

# %%
plot_graph(google_stock_data['Adj Close'], google_stock_data.columns[0])

# %%
# Understand the concept of Moving Average : beneficial in stock predicting.
for i in range(2004, 2025):
    print(i, list(google_stock_data.index.year).count(i))

# %%
# calculate the moving average for Adj Close for previous 250 days 
google_stock_data['MA for 250 days'] = google_stock_data['Adj Close'].rolling(250).mean()

# %%
google_stock_data.tail(10)

# %%
plot_graph(google_stock_data[['Adj Close', 'MA for 250 days']], google_stock_data.columns[6])

# %%
google_stock_data['Percentage change for Adj Close'] = google_stock_data['Adj Close'].pct_change()

# %%
google_stock_data[['Adj Close', 'Percentage change for Adj Close']].tail()

# %%
plot_graph(google_stock_data[['Percentage change for Adj Close']], google_stock_data.columns[7])

# %% [markdown]
# ### Preprocessing of the Data

# %%
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from sklearn.model_selection import train_test_split

# %%
scalar = MinMaxScaler(feature_range = (0, 1))
adj_close_price = google_stock_data[['Adj Close']]
scaled_adj_close_price = scalar.fit_transform(adj_close_price)

# %%
len(scaled_adj_close_price)

# %%
# creating inputs and labels
# input_size = 100
# output = 1 

inputs = []
labels = []

for i in range(100, len(scaled_adj_close_price)):
    inputs.append(scaled_adj_close_price[i - 100 : i])
    labels.append(scaled_adj_close_price[i])
    
inputs, labels = np.asarray(inputs), np.asarray(labels)

# %%
len(inputs), len(inputs[0]), len(labels)

# %%
# splitting of inputs and labels into train, validation and test
inputs_train, inputs_test, labels_train, labels_test = train_test_split(inputs, labels, test_size = 0.4, random_state = 42)
inputs_val, inputs_test, labels_val, labels_test = train_test_split(inputs_test, labels_test, test_size = 0.5, random_state = 42)

# %%
len(inputs_train), len(inputs_val), len(inputs_test)

# %% [markdown]
# ### Building the Neural Network

# %%
from keras.models import Sequential
from keras.layers import Dense, LSTM

# %%
model = Sequential()
model.add(LSTM(128, return_sequences = True, input_shape = (100, 1)))
model.add(LSTM(64, return_sequences = False))
model.add(Dense(25))
model.add(Dense(1))


# %%
model.summary()

# %%
model.compile(optimizer = 'adam', loss = 'mean_squared_error')

# %%
history = model.fit(inputs_train, labels_train, batch_size = 50, epochs = 50, validation_data = (inputs_val, labels_val))

# %%
# making predictions
predictions = model.predict(inputs_test)

# %%
predictions.shape

# %%
inv_predictions = scalar.inverse_transform(predictions)
inv_actuals = scalar.inverse_transform(labels_test)

# %%
# Visualising the predictions with actuals
plotting_data = pd.DataFrame(
    {
        'predictions' : inv_predictions.reshape(-1), 
        'actuals' : inv_actuals.reshape(-1)
    },
    index = google_stock_data.index[(len(inputs_train) + len(inputs_val) + 100) : ]
)

# %%
inv_predictions.reshape(-1).shape

# %%
# Error calculation
rmse = np.sqrt(np.mean((inv_predictions - inv_actuals) ** 2))

# %%
print("RSME for test data set", rmse)

# %%
# saving the model
model.save('google_stock_predictor.keras')


