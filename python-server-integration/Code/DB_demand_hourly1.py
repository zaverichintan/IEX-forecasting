
# coding: utf-8

# In[1]:


import pandas as pd
from pymongo import MongoClient

import numpy as np
import pyflux as pf
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error


# In[2]:


client = MongoClient('localhost', 27017)
db = client['epf_db']
collection = db['hourly__state_demand_input']
collection_temp_in = db['temperature_input']
collection_temp_out = db['temperature_output']
state_list = pd.DataFrame(list(collection.distinct("State")))
# print(state_list)

temp_in = pd.DataFrame(list(collection_temp_in.find({})), dtype=float)
temp_out = pd.DataFrame(list(collection_temp_out.find({})), dtype=float)

temp_in.sort_values(by=['Date'], inplace=True)
temp_in.set_index(pd.DatetimeIndex(temp_in.Date),inplace=True)
temp_in.drop(columns=['Date','_id'], inplace=True)
temp_in.fillna(0,inplace=True)

temp_out.sort_values(by=['iso_q_date'], inplace=True)
temp_out.set_index(pd.DatetimeIndex(temp_out.iso_q_date),inplace=True)
temp_out.drop(columns=['Date','_id'], inplace=True)
temp_out.fillna(0,inplace=True)


# In[3]:


# state city relation
state_to_city = pd.read_csv('../Data/sheet_to_city.csv')

def coerce_df_columns_to_numeric(df, column_list):
    temp_in[column_list] = temp_in[column_list].apply(pd.to_numeric, errors='coerce')

coerce_df_columns_to_numeric(temp_in, temp_in.columns)
# Creating States having two cities
temp_in['Surat'] = (temp_in['Surat'] + temp_in['Ahemdabad'])/2
temp_in['Nagpur'] = (temp_in['Nagpur'] + temp_in['Mumbai'])/2
temp_in['Manglore'] = (temp_in['Manglore'] + temp_in['Banglore'])/2
temp_in['Agra'] = (temp_in['Agra'] + temp_in['Lucknow'])/2
temp_in.fillna(0)

temp_in_state = temp_in.drop(columns=['Mumbai', 'Ahemdabad','Banglore', 'Lucknow'])
old_names = state_to_city.City1
new_names = state_to_city.State
temp_in_state.rename(columns=dict(zip(old_names, new_names)), inplace=True)

temp_state = temp_in_state.append(temp_out)


# In[4]:


# df.set_index(pd.DatetimeIndex(df.Date),inplace=True)
# df.drop(columns=['Date'],inplace=True)
state = 'Gujarat'
temp_state = temp_state[[state]]
temp_state.plot()

df = pd.DataFrame(list(collection.find({"State":state})))

df = df.sort_values(by=['Date'])
df.set_index(pd.DatetimeIndex(df.Date),inplace=True)
df.drop(columns=['_id','Date'], inplace=True)
df


# In[5]:


state_wise_demand_temp = pd.merge(df,temp_state, left_index=True, right_index=True)
state_wise_demand_temp.rename(columns={state:'Temperature'},inplace=True)
state_wise_demand_temp


# In[6]:


data = state_wise_demand_temp


# In[7]:


data = data.fillna(0)
data['new_time'] = [d.time().hour for d in data.index]


# In[8]:


data


# In[ ]:


output = pd.DataFrame()
for time in range(1):
    a = data.loc[data['new_time'] == time]
    mask = a.Demand <= 0
    column_name = 'Demand'
    a.loc[mask, column_name] = 1

    a['Demand'] = (a['Demand'])/500
    
#     dates_demand = a.index.values
    a_train = a[:1310]
    a_test = a[1310:]
    print(a_test.shape)

    model = pf.ARIMAX(data=a_train, formula='Demand~Temperature+Occasion+Election+Gazetted_Holiday+Weekend',
                      ar=4, ma=0, family=pf.Normal())
    x = model.fit()
#     x.summary()
    p = model.predict(h=1300, oos_data=a_test)
    p.Demand = p.Demand*500
    output = output.append(p)


# In[ ]:


output.sort_index()


# In[ ]:


output.plot()


# In[ ]:


temp_out['Gujarat'].plot()

