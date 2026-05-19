print("Answering question 3...")

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from wittgenstein import RIPPER
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

#will a certain flight be recommended or not?

#open dataset
df= pd.read_csv('Data/Airline_Review.csv')
df.columns = df.columns.str.strip()

#drop unhelpful columns
df= df.drop(columns=[
    'Unnamed: 0', 'Review_Title', 'Review Date', 'Verified', 'Review', 'Aircraft', 'Route', 'Date Flown'])


#handle null values
#replace the string "n" with null also change it from a str to numeric
df = df.replace("n", np.nan)
df["Overall_Rating"] = pd.to_numeric(df["Overall_Rating"], errors="coerce")
df["Overall_Rating"]= df["Overall_Rating"].fillna(df["Overall_Rating"].median())
df["Type Of Traveller"] = df["Type Of Traveller"].fillna("Unknown")
#I'm just setting nulls as economy class since that is the overwhelming majority for seat type
df["Seat Type"]=df["Seat Type"].fillna("Economy Class")
#replace numeric nulls with median
df["Seat Comfort"] = df["Seat Comfort"].fillna(df['Seat Comfort'].median())
df["Cabin Staff Service"] = df["Cabin Staff Service"].fillna(df['Cabin Staff Service'].median())
df["Food & Beverages"] = df["Food & Beverages"].fillna(df['Food & Beverages'].median())
df["Ground Service"] = df["Ground Service"].fillna(df['Ground Service'].median())
df["Inflight Entertainment"] = df["Inflight Entertainment"].fillna(df['Inflight Entertainment'].median())
df["Wifi & Connectivity"] = df["Wifi & Connectivity"].fillna(df['Wifi & Connectivity'].median())
df["Value For Money"] = df["Value For Money"].fillna(df['Value For Money'].median())

#handle anomalies using isolation forest, this will search for anomalies using combinations of columns rather than 1
def detect_outliers_isolation_forest(df):

    categorical_cols = ["Airline Name", "Type Of Traveller", "Seat Type"]
    numeric_cols = ["Overall_Rating", "Seat Comfort", "Cabin Staff Service",
                    "Food & Beverages", "Ground Service",
                    "Inflight Entertainment", "Wifi & Connectivity",
                    "Value For Money"]

    # encode categorical and keep numeric
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols)
        ]
    )

    X = preprocessor.fit_transform(df)

    clf = IsolationForest(contamination=0.05, random_state=42)
    labels = clf.fit_predict(X)

    return labels
df["anomaly"] = detect_outliers_isolation_forest(df)
#print the outliers
print(df[df["anomaly"]==-1])
#keep only non-anomalies
df_clean = df[df["anomaly"]==1]

#get dummy variables

df_clean = df_clean.drop(columns=["anomaly"])

df_clean = pd.get_dummies(
    df_clean,
    columns=['Airline Name', 'Type Of Traveller', 'Seat Type']
)

#sepaarate independent and target features
indpt_features = df_clean.drop(columns=['Recommended'])
targ_feature = df_clean['Recommended']

#print(df["Overall_Rating"].dtype)
#print(df.isnull().sum())

#build model for decision tree and get metrics
dt= DecisionTreeClassifier()
dt.fit(indpt_features, targ_feature)
print("****Decision Tree model****")
print(metrics.classification_report(targ_feature, cross_val_predict(dt, indpt_features, targ_feature, cv=5)))

#build model for KNN and get metrics
knn= KNeighborsClassifier(n_neighbors=7)
knn.fit(indpt_features, targ_feature)
print('****K nearest neighbor model****')
print(metrics.classification_report(targ_feature, cross_val_predict(knn, indpt_features, targ_feature, cv=5)))

# build Bayes classifier model and get metrics
bayes= MultinomialNB()
bayes.fit(indpt_features, targ_feature)
print("****Naives Bayes model****")
print(metrics.classification_report(targ_feature, cross_val_predict(bayes, indpt_features, targ_feature, cv=5)))


#rule based model and metrics
#use boolean for RIPPER
df_clean["Recommended"] = (
    df_clean["Recommended"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

indpt_features = df_clean.drop(columns=["Recommended"])
targ_feature = df_clean["Recommended"]

#get model and metrics using cross validation
cv= StratifiedKFold(n_splits=5)
all_y_true = []
all_y_pred = []

#For each fold, get the train and test set and compute metrics
for train_index, test_index in cv.split(indpt_features, targ_feature):
    x_train = indpt_features.iloc[train_index]
    x_test = indpt_features.iloc[test_index]
    y_train = targ_feature.iloc[train_index]
    y_test = targ_feature.iloc[test_index]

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

