import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df=pd.read_csv("/Users/tulluritribhuvan/Downloads/Video_Games_Sales_as_at_22_Dec_2016.csv")
df['User_Score'] = pd.to_numeric(df['User_Score'], errors='coerce')
df['User_Score'] = df['User_Score'].fillna(df['User_Score'].median())
df['User_Score'] = df['User_Score'].astype('int') 
#initial missing data
'''print(df.isna().sum())'''
#segregating object and numreical columns
cat_col=["Platform","Genre","Publisher","Rating"]
num_col=["Year_of_Release","NA_Sales","EU_Sales","JP_Sales","Other_Sales","Critic_Score","User_Score"]
# Plot missing values
missing_counts = df.isna().sum()
plt.figure(figsize=(12,6))
plt.bar(missing_counts.index, missing_counts.values, color='salmon')
plt.title("Missing Values per Column")
plt.xlabel("Columns")
plt.ylabel("Number of Missing Values")
plt.xticks(rotation=45, ha='right')
plt.show()
# converting all 'tbd' or any other invalid string to NaN's
for col in num_col:
    df[col] = pd.to_numeric(df[col], errors='coerce') 
#dropping the NaN's of the below colunm's NaN's as there are very less and wont effect much
df = df.dropna(subset=['Name', 'Genre'])

df['Publisher']=df['Publisher'].fillna(df['Publisher'].mode()[0])
df['Year_of_Release']=df['Year_of_Release'].fillna(df['Year_of_Release'].mode()[0])
#since the skew is high for below columns i had to use median to restrict it from going extreme
df['Critic_Score']=df['Critic_Score'].fillna(df['Critic_Score'].median())
df['Critic_Count']=df['Critic_Count'].fillna(df['Critic_Count'].median())
df['User_Score']=df['User_Score'].fillna(df['User_Score'].median())
df['User_Count']=df['User_Count'].fillna(df['User_Count'].median())
#since the missing values for below columns is above ~40% I added unknown instead of assinging some value to them
df['Developer'] = df['Developer'].fillna('Unknown')
df['Rating'] = df['Rating'].fillna('Unknown')
X=df.drop("Global_Sales",axis=1)
y=df["Global_Sales"]
df.head()
df.info()
#Frequ of each column
for col in num_col:
    plt.hist(df[col].dropna(),bins=50,color="skyblue",edgecolor="black")
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('freq')
    plt.show()
# Global Sales by Year
yearly_sales = df.groupby('Year_of_Release')['Global_Sales'].sum()
plt.plot(yearly_sales.index, yearly_sales.values, marker='o')
plt.title("Global Sales by Year")
plt.xlabel("Year of Release")
plt.ylabel("Global Sales (millions)")
plt.grid(True)
plt.show()
# Global Sales by Platform
platform_sales = df.groupby('Platform')['Global_Sales'].sum()
plt.barh(platform_sales.index, platform_sales.values, color='skyblue')
plt.title("Global Sales by Platform")
plt.xlabel("Global Sales (millions)")
plt.ylabel("Platform")
plt.show()
#finding skew of each num_column
for col in num_col:
    print(f"col: {col} skew:{df[col].skew()}")

num_col=["Year_of_Release","NA_Sales","EU_Sales","JP_Sales","Other_Sales","Critic_Score","User_Score"]
for col in num_col:
    plt.boxplot(df[col].dropna(),patch_artist=True)
    plt.xlabel(col)
    plt.ylabel("outliers")
    plt.show()
cat_col = ["Platform","Genre","Publisher","Developer","Rating"]
#encoding and normalization->preprocessing
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
preprocessor=ColumnTransformer(transformers=[("cat",OneHotEncoder(handle_unknown="ignore"),cat_col),("num",StandardScaler(),num_col)])

#training the model
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
#the below import is for tuning with hyperparameters
from sklearn.model_selection import RandomizedSearchCV
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=50)
X_train=preprocessor.fit_transform(X_train)
X_test=preprocessor.transform(X_test)
para={'n_estimators': [100, 150, 200,250],
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 4]
     }
#on using hyperparameter tuning as there are many no of folds and finding the best parameter with least error
'''rf=RandomForestRegressor(random_state=50)
random=RandomizedSearchCV(estimator=rf,param_distributions=para,n_iter=15,scoring='r2',n_jobs=-1,verbose=2,random_state=50)
random.fit(X_train,y_train)
y_pred=random.predict(X_test)
print("Best Parameters:", random.best_params_)
print("Best R2 Score:", random.best_score_)'''
rf=RandomForestRegressor(n_estimators=100,max_depth=10,min_samples_split=20,random_state=50)
rf.fit(X_train,y_train)
y_pred=rf.predict(X_test)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"MAE: {mae}")
print(f"mse: {mse}")
print(f"r2: {r2}")

 