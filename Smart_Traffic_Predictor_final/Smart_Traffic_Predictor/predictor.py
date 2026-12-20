import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

FEATURES=['Distance','Transport','Traffic']

def train_model(df):
    X = pd.get_dummies(df[FEATURES],dtype=float)
    y = df.Duration
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.25,random_state=42)
    model = LinearRegression().fit(X_train,y_train)
    residuals = y_test.to_numpy()-model.predict(X_test)
    return model,X.columns,residuals,mean_absolute_error(y_test,model.predict(X_test))

def predict(model,columns,residuals,distance,transport,traffic,available):
    row = pd.DataFrame([[distance,transport,traffic]],columns=FEATURES)
    X = pd.get_dummies(row,dtype=float).reindex(columns=columns,fill_value=0)
    minutes = max(0,float(model.predict(X)[0]))
    risk = np.mean(minutes+residuals>available)
    allowance = max(0,int(np.ceil(minutes+np.quantile(residuals,.9))))
    return minutes,risk,allowance
