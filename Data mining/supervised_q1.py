print("Answering question 1...")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from wittgenstein import RIPPER

#Open and read the dataset
df= pd.read_csv('Data/Flights.csv')
#stratified sampling
df = df.groupby('Airport Name', group_keys=False).sample(frac=0.1, random_state=42)

# #Drop useless columns
df= df.drop(columns=df.columns[[0,1,2,3,4,5,7,8,9,10,13]])

#Extract the month from departure date
df['Departure Date']= pd.to_datetime(df['Departure Date'], format='mixed').dt.month

#Copy the df to apply rule based
original_df= df.copy()

#get dummy variables
df= pd.get_dummies(df, columns=['Airport Name', 'Arrival Airport'])

#separate independent features and target features
ind_features= df.drop(columns=['Flight Status'])
target_feature= df['Flight Status']
#get train and test records
x_train, x_test, y_train, y_test= train_test_split(ind_features, target_feature, train_size=0.7)


#build model for decision tree and get metrics
dt= DecisionTreeClassifier()
dt.fit(x_train, y_train)
print("****Decision Tree model****")
print(metrics.classification_report(y_test, dt.predict(x_test)))

#build model for KNN and get metrics
knn= KNeighborsClassifier(n_neighbors=7)
knn.fit(x_train, y_train)
print('****K nearest neighbor model****')
print(metrics.classification_report(y_test, knn.predict(x_test)))

# build Bayes classifier model and get metrics
bayes= MultinomialNB()
bayes.fit(x_train, y_train)
print("****Naives Bayes model****")
print(metrics.classification_report(y_test, bayes.predict(x_test)))

# Build rule-based model and get metrics
original_df['Departure Date']= pd.to_datetime(df['Departure Date'], format='%m').dt.month_name()
ind_features= original_df.drop(columns=['Flight Status'])

#Transform our class variable to binary variable to make ripper work
target_feature= original_df['Flight Status'].map({'Delayed':0, 'Cancelled':0, 'On Time':1})
""" Rules generated will be associated with on time """

#get train and test records
x_train, x_test, y_train, y_test= train_test_split(ind_features, target_feature, train_size=0.7)
rules= RIPPER()
rules.fit(x_train, y_train)
print("****Rule-based model****")
print(metrics.classification_report(y_test, rules.predict(x_test)))
print('Below are rules extracted from rule-based model')
for rule in rules.ruleset_:
    print(rule)
  