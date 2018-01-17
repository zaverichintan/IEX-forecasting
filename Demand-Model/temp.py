import numpy as np
import pyflux as pf
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error

data = pd.read_excel('data/Daily/MaharashtraHistoricalBaseDemand.xlsx')

data = data.fillna(0)
data = data.rename(columns={'Gazetted Holiday':'GH'})
data = data.reset_index().set_index('Date').drop(columns=['index'])
data = data.drop(columns=['State','Day'])

df_temp_in = pd.read_csv('data/Temprature Mastersheet(1).csv',parse_dates=[0], index_col=0)

df_temp = df_temp_in.loc[:,'Time.Block':'Mumbai']

from datetime import datetime 
df_temp["Date_time"] = pd.Timestamp(datetime(2012, 5, 1))

for i in range(len(df_temp)): 
# for i in range(4680):
    print(i)
    hour = int(df_temp["Time.Block"][i].split()[0].split(':')[0]) 
#     print(hour)
    df_temp.Date_time[i] = df_temp.index[i].replace(hour = hour)
df_temp = df_temp.set_index('Date_time')
df_temp.drop(['Time.Block'], axis = 1, inplace = True)
df_temp.to_csv('data/temp_mumbai_hourly_formated.csv')
df_temp_downsamp = df_temp.resample('D').mean()

df_temp_downsamp.to_csv('data/Daily/temp_mumbai_daily_formated.csv')
df_temp_downsamp = df_temp_downsamp.rename(columns={'Mumbai':'Temperature'})
data = data.drop(columns=['Temperature'])
concat_data = pd.merge(data, df_temp_downsamp, left_index=True, right_index=True)
concat_data.to_csv('data/Daily/consolidated_to_be_used.csv')

