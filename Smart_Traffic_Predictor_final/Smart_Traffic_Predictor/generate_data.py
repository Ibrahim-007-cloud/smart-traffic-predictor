import numpy as np
import pandas as pd

def generate_data(n=200):
    rng = np.random.default_rng(42)
    distance = rng.integers(2, 41, n)
    transport = rng.choice(['Car', 'Motorcycle', 'Bus / Van'], n)
    traffic = rng.choice(['Light', 'Moderate', 'Heavy'], n, p=[.3,.4,.3])
    rate = pd.Series(transport).map({'Car':1.6,'Motorcycle':1.3,'Bus / Van':2.0}).to_numpy()
    delay = pd.Series(traffic).map({'Light':0,'Moderate':10,'Heavy':25}).to_numpy()
    duration = np.maximum(5, np.rint(5 + distance*rate + delay + rng.normal(0,8,n))).astype(int)
    class_time = rng.choice([510,540,600],n)
    departure = class_time-rng.integers(25,91,n)
    arrival = departure+duration
    return pd.DataFrame({'ID':np.arange(1,n+1),'Distance':distance,'Transport':transport,'Traffic':traffic,'Departure':departure,'Arrival':arrival,'Class Time':class_time,'Duration':duration,'Late':arrival>class_time})

if __name__ == '__main__':
    generate_data().to_csv('data.csv',index=False)
    print('Created data.csv with 200 simulated records.')
