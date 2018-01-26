
# coding: utf-8

# In[22]:


import pandas as pd
import numpy as np
from pymongo import MongoClient


# In[40]:


client = MongoClient('localhost', 27017)
db = client['epf_db']
collection = db['temperature_input']
output_collection = db['temperature_output']
df = pd.DataFrame(list(collection.find()), dtype=float)
df.drop(columns=['_id'], inplace=True)
df.fillna(0, inplace=True)
df.sort_values(by=['Date'],inplace=True)


# In[41]:


df.set_index(pd.DatetimeIndex(df.Date),inplace=True)
df.drop(columns=['Date'],inplace=True)
df.columns


# In[42]:


state_to_city = pd.read_csv('../Data/sheet_to_city.csv')

def coerce_df_columns_to_numeric(df, column_list):
    df[column_list] = df[column_list].apply(pd.to_numeric, errors='coerce')

coerce_df_columns_to_numeric(df, df.columns)

df['Surat'] = (df['Surat'] + df['Ahemdabad'])/2
df['Nagpur'] = (df['Nagpur'] + df['Mumbai'])/2
df['Manglore'] = (df['Manglore'] + df['Banglore'])/2
df['Agra'] = (df['Agra'] + df['Lucknow'])/2

df.fillna(0)
df1 = df.drop(columns=['Mumbai', 'Ahemdabad','Banglore', 'Lucknow'])
# statewise_temperature = d


# In[43]:


old_names = state_to_city.City1
new_names = state_to_city.State
df1.rename(columns=dict(zip(old_names, new_names)), inplace=True)


# In[82]:


import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AR
from statsmodels.tsa.arima_model import ARIMA
from sklearn.metrics import mean_squared_error
import pyflux as pf
from math import sqrt

def mean_absolute_percentage_error(y_true, y_pred): 
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


# In[83]:


output = pd.DataFrame()
counter = 0 
print(df.tail(1).index)

# state wise prediction
for i in df1.columns[0:5]:
    print(i)
#     print(df1[i])
    
    state_data = df1[[i]]
    X = state_data.values
    train = X
    
    days_to_forecast = 43800
    
    # train autoregression
    model = AR(X)
    model_fit = model.fit()
    window = model_fit.k_ar
    coef = model_fit.params
    window

    # walk forward over time steps in test
    history = train[len(train)-window:]
    history = [history[i] for i in range(len(history))]
    predictions = list()
    
    for t in range(days_to_forecast):
        length = len(history)
        lag = [history[i] for i in range(length-window,length)]
        yhat = coef[0]
        for d in range(window):
            yhat += coef[d+1] * lag[window-d-1]
        obs = X[t]
        predictions.append(yhat)
        history.append(obs)

    plt.plot(train)
#    plt.show()
    plt.plot(predictions, color='green')
    plt.legend(['Forecasted'], loc='upper left')
#    plt.show()
    
    new_dates = pd.date_range('2017-12-31 17:30:00', periods=days_to_forecast, freq='H')

    state_output = pd.DataFrame(predictions,index=new_dates,columns=[i])

    
    if(counter == 0):
        print("in here")
        output = state_output
        counter = counter + 1
    else:
        output = pd.merge(output,state_output, left_index=True, right_index=True)


# In[84]:


output


# In[85]:


# output.to_csv('temp_output_hourly_all_states.csv')
output['Date'] = output.index
# output['Date'] = pd.datetime(output['Date'])
output.T


# In[88]:


import json
records = json.loads(output.T.to_json()).values()
records


# In[87]:


db.output_collection.insert(records)

