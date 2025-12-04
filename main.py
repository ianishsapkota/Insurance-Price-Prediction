import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression

df = pd.read_csv("insurance.csv")
x = df.iloc[:,:-1].values
y = df.iloc[:,-1].values

categorical_col = ['sex','smoker','region']
numerical_col = ['age','bmi','children']

ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), [1, 4, 5])],remainder='passthrough')
x = ct.fit_transform(x)

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2,random_state = 0)

lr = LinearRegression()
lr.fit(x_train,y_train)

y_pred = lr.predict(x_test)
np.set_printoptions(suppress=True)
print(y_pred)