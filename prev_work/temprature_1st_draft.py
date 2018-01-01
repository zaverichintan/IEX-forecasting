import pandas as pd
import numpy as np
from statsmodels.tsa.arima_model import ARIMA
# Reading input data
temp_data = pd.read_csv('./temperature_data.csv')

# converting date to index
temp_data=temp_data.set_index(pd.to_datetime(temp_data['Date'], format='%m/%d/%Y'))
temp_data = temp_data.drop('Date',axis =1)

# running code for hourly interval
# currently running for 1 interval
i = 0
for name,group in temp_data.groupby('Time.Block'):
    i += 1
    if i ==1:
        ts = temp_data.loc[temp_data['Time.Block']== name,['Mumbai']]
        ts_log = np.log(ts)
#         keeping p,d,q variables same as R code and running with freqency of calendar year(same as 365.25)
        model = ARIMA(ts_log, order=(3,1,5),freq='D')  
        results_AR = model.fit(disp=0)
        predictions_ARIMA_diff = pd.Series(results_AR.fittedvalues, copy=True)
        predictions_ARIMA_diff_cumsum = predictions_ARIMA_diff.cumsum()
        predictions_ARIMA_log = pd.Series(float(ts_log.iloc[0]), index=ts_log.index)
        predictions_ARIMA_log = predictions_ARIMA_log.add(predictions_ARIMA_diff_cumsum,fill_value=0)
#         out = [{'predict':np.exp(predictions_ARIMA_log)}]
        out = pd.DataFrame()
        out['predict'] = np.exp(predictions_ARIMA_log)
		out['Time.Block'] = name
