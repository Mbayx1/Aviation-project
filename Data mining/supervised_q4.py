print("Answering question 4...")

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from wittgenstein import RIPPER
from sklearn.neural_network import MLPClassifier

#can we use ratings of different airline amenities to tell what class someone flies in?
#There might not be a clear relationship but I want to try it

#combine the training and test set for now
df= pd.concat([pd.read_csv('Data/Airline_Satisfaction_train.csv'), pd.read_csv('Data/Airline_Satisfaction_test.csv')])
#unfortunately anything over 5% takes FOREVER
df= df.sample(frac=0.05, random_state=42)

#get rid of unhelpful columns
df= df.drop(df.columns[[0,1,2,3,4,5,7,9,10,11,13, 18,19, 21,22,23,24]], axis=1)

original_df= df.copy()


#separate independent and target features 
indpt_features = df.drop(columns=['Class'])
targ_feature = df['Class']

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

#build ANN model and get metrics
ann= MLPClassifier(hidden_layer_sizes=(20,10,10), activation='relu', max_iter=600)
ann.fit(indpt_features, targ_feature)
print('****Artificial Neural Network model****')
print(metrics.classification_report(targ_feature, cross_val_predict(ann, indpt_features, targ_feature, cv=5)))

#for ripper there are 3 class labels
#sort the class labels from least to most counts
x_train, x_test, y_train, y_test= train_test_split(indpt_features, targ_feature, train_size=0.7)
class_counts = targ_feature.value_counts()
ordered_classes = class_counts.sort_values().index.tolist()

print("Class order:", ordered_classes)

models = {}

for c in ordered_classes:
    print(f"Training class: {c}")

    # binary target this class vs rest
    y_binary = (y_train == c).astype(int)

    model = RIPPER()
    model.fit(x_train, y_binary)

    models[c] = model

def predict_ordered(X):
    preds = []

    for i in range(len(X)):
        row = X.iloc[[i]]

        chosen = None

        for c in ordered_classes:
            model = models[c]

            if model.predict(row)[0] == 1:
                chosen = c
                break


        if chosen is None:
            chosen = ordered_classes[-1]

        preds.append(chosen)

    return np.array(preds)

print("****Rule-based model****")

pred = predict_ordered(x_test)

print(metrics.classification_report(y_test, pred))

for c, model in models.items():
    print(f"\nRules for class: {c}")
    for rule in model.ruleset_:
        print(rule)