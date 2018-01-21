import numpy as np
import pyflux as pf
from datetime import datetime
import matplotlib.pyplot as plt

import pandas as pd
from sklearn.metrics import mean_squared_error
data = pd.read_csv('data/Daily/consolidated_to_be_used.csv')

data = data.fillna(0)

data = data.rename(columns={'Unnamed: 0':'Date', 'Normal Demand':'Demand'})
data = data.reset_index().set_index('Date').drop(columns=['index'])
data.Demand.plot()
for year in range(2014,2018):
    print(year)
    str_start_date = str(year) +'-01-01'
    str_end_Date = str(year) + '-12-31'
    factor = 1
    if(year == 2014):
        factor = 12/7
    summ = data.loc[str_start_date : str_end_Date ,'Demand'].sum() *factor
    
    print(summ)
    print(data.loc[str_start_date : str_end_Date ,'Demand'].count())
    data.loc[str_start_date : str_end_Date ,'Demand'] = data.loc[str_start_date : str_end_Date ,'Demand'] / summ

data.Demand.plot()
# data.Demand = np.log(data.Demand)
data_train = data[:-347]
data_test = data[-347:]
data_train.Demand.plot()
data_test.Demand.plot()
model = pf.ARIMAX(data=data_train, formula='Demand~Temperature+Occasion+Election+GH+Weekend',
                  ar=2, ma=2, family=pf.Normal())

x = model.fit("MLE")
x.summary()

print(data_test)
d = model.predict(h=347, oos_data=data_test)

