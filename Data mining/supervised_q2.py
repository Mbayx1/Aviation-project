print("Answering question 2...")

import pandas as pd
from sklearn.preprocessing import LabelEncoder, normalize
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from wittgenstein import RIPPER
from sklearn.neural_network import MLPClassifier



#Read our dataset and concat the training set and the test set together to make the cleaning step easier
df= pd.concat([pd.read_csv('Data/Airline_Satisfaction_train.csv'), pd.read_csv('Data/Airline_Satisfaction_test.csv')])
#Random sapling
df= df.sample(frac=0.2, random_state=42)

#Drop useless columns
colname= df.columns
df= df.drop(columns=colname[[0,1]])

#Replace missing values for Arrival Delay with 0
df['Arrival Delay in Minutes']= df['Arrival Delay in Minutes'].fillna(0)

#Reduce number of columns by taking the mean of related columns
df['In-Flight Satisfaction']= round(df[colname[[8,9,11,12,14,15,16,17,18,20,21]]].mean(axis=1), 0)
df['Booking Satisfaction']=round(df[colname[[10,13,19]]].mean(axis=1) ,0)
df['Delay time']= round(df[colname[[22,23]]].sum(axis=1), 0)
df= df.drop(columns=colname[[8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23]])

#Copy the df to apply rule based
original_df= df.copy()

#Normalize the numerical features
numeric_cols= ['Age','Flight Distance','In-Flight Satisfaction','Booking Satisfaction']
df[numeric_cols]= normalize(df[numeric_cols])

#hot encode categorical variables
encoder= LabelEncoder()
for col in ['Gender','Customer Type','Type of Travel','Class']:
    df[col]= encoder.fit_transform(df[col])
#     print(f'{col} -----> {encoder.classes_}') #Display what number each value is mapped to

#separate independent features and target features
ind_features= df.drop(columns=['satisfaction'])
target_feature= df['satisfaction']

#build model for decision tree and get metrics
dt= DecisionTreeClassifier()
dt.fit(ind_features, target_feature)
print("****Decision Tree model****")
print(metrics.classification_report(target_feature, cross_val_predict(dt, ind_features, target_feature, cv=5)))

#build model for KNN and get metrics
knn= KNeighborsClassifier(n_neighbors=7)
knn.fit(ind_features, target_feature)
print('****K nearest neighbor model****')
print(metrics.classification_report(target_feature, cross_val_predict(knn, ind_features, target_feature, cv=5)))

# build Bayes classifier model and get metrics
bayes= MultinomialNB()
bayes.fit(ind_features, target_feature)
print("****Naives Bayes model****")
print(metrics.classification_report(target_feature, cross_val_predict(bayes, ind_features, target_feature, cv=5)))

#build ANN model and get metrics
ann= MLPClassifier(hidden_layer_sizes=(10,10,10), activation='relu')
ann.fit(ind_features, target_feature)
print('****Artificial Neural Network model****')
print(metrics.classification_report(target_feature, cross_val_predict(ann, ind_features, target_feature, cv=5)))

#build model for rule based and get metrics

# Discretize continous features by binning
original_df['Age']= pd.cut(original_df['Age'], bins=[7,13,20,40,100], labels=['Kid','Teenager','Adult','Senior citizen'])
original_df['Flight Distance']= pd.cut(original_df['Flight Distance'], bins=5)
original_df['Delay time']= pd.cut(original_df['Delay time'], bins=3)
#Transform satisfaction score into likert scale categories
def to_likert(row):
    if row==1:
        return 'extremely dissatisfied'
    elif row==2:
        return 'dissatisfied'
    elif row==3:
        return 'Neutral'
    elif row==4:
        return 'satisfied'
    elif row==5:
        return 'extremely satisfied'
    else:
        return 'Not applicable'
original_df['In-Flight Satisfaction']= original_df['In-Flight Satisfaction'].apply(lambda row: to_likert(row))
original_df['Booking Satisfaction']= original_df['Booking Satisfaction'].apply(lambda row: to_likert(row))

#separate independent features and target features
ind_features= original_df.drop(columns=['satisfaction'])
#Transform our class variable to binary variable to make ripper work
target_feature= original_df['satisfaction'].map({'satisfied':1 , 'neutral or dissatisfied':0})
""" Rules generated will be associated Satisfied"""

#get model and metrics using cross validation
cv= StratifiedKFold(n_splits=5)
all_y_true = []
all_y_pred = []

#For each fold, get the train and test set and compute metrics
for train_index, test_index in cv.split(ind_features, target_feature):
    x_train = ind_features.iloc[train_index]
    x_test = ind_features.iloc[test_index]
    y_train = target_feature.iloc[train_index]
    y_test = target_feature.iloc[test_index]

    rules = RIPPER()
    rules.fit(x_train, y_train)

    y_pred = rules.predict(x_test)
    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

print("****Rule-based model****")
print(metrics.classification_report(all_y_true, all_y_pred))
print('Below are rules extracted from rule-based model')
for rule in rules.ruleset_:
    print(rule)
    


