import numpy as np
import pandas as pd
from scipy import stats

def hypothesis_tests(df):
    n = len(df)
    p = df.Late.mean()
    z = (p-.25)/np.sqrt(.25*.75/n)
    car = df.loc[df.Transport=='Car','Duration']
    bike = df.loc[df.Transport=='Motorcycle','Duration']
    t, tp = stats.ttest_ind(car,bike,equal_var=False)
    table = pd.crosstab(df.Traffic,df.Late)
    chi, cp, dof, expected = stats.chi2_contingency(table)
    return pd.DataFrame({'Test':['One-proportion Z','Welch T','Chi-square'],'Statistic':[z,t,chi],'p-value':[stats.norm.sf(z),tp,cp]}), table, expected
