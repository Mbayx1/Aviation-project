print("Answering question 6...")

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA 
from apyori import apriori
from sklearn.metrics import silhouette_score

#Open and read our dataset
df= pd.read_csv('Data/Airline_Delay_Cause.csv')

#Drop useless columns
df= df.drop(columns=['year','carrier','airport','carrier_name','airport_name', 'arr_flights','arr_delay', 'arr_del15',
                     'carrier_ct','weather_ct','nas_ct','security_ct','late_aircraft_ct','arr_cancelled','arr_diverted'])
header=df.columns

#Remove rows that contain missing values
df= df.dropna()

""" Clustering"""
#Normalize the data
normal_df= normalize(df)

#Find optimal K using elbow method
SSE=[]
for i in range(2,11):
    model= KMeans(n_clusters=i, init='k-means++')
    model.fit(normal_df)
    SSE.append(model.inertia_)

#Plot the graph to find optimal k
plt.plot(range(2,11), SSE, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel('WCSS')
plt.title("WCSS by number of clusters")
plt.show()

#fit the clustering model
model = KMeans(n_clusters=4, init='k-means++')
model.fit(normal_df)


#Print the cluster centers
print('The cluster centers: ')
centers=pd.DataFrame(model.cluster_centers_, columns=header, index=['Center 1','Center 2','Center 3','Center 4'])
print(centers.T)

#Print the within SSE
print(f'The within sum of squared errors is: {model.inertia_}')
#Print the sihouette score
print(f'The silhouette score is: {silhouette_score(normal_df,model.labels_)}')

#3D visualization of resulting clusters
plt.figure(figsize=(15,15))
ax = plt.axes(projection='3d')
plt.title("Cluster Assignments")

#Use PCA to reduce dimensionality to 3d
pca= PCA(n_components=3)
axis= pca.fit_transform(normal_df)
ax.scatter3D(axis[:, 0], axis[:, 1], axis[:, 2],c=model.labels_)
plt.show()

"""Association rule mining"""
#Convert month number to month name (Make rules easier to understand)
df['month']= pd.to_datetime(df['month'], format='%m').dt.month_name()

#Transform the delay features into binary features indicating whether a feature caused at least one delay
#An airplane is considered delayed if its 15 or more minutes late
delayed_df= df.drop(columns=['month']) >= 15
df= pd.concat([df['month'],delayed_df], axis=1)

# Transform binary transactions into a list of list of transanctions
header= list(delayed_df.columns)
transactions=[]
for index,row in df.iterrows():
    trans=[]
    #Append the month and carrier to the list
    trans.append(row['month'])
    for col in header:
        #Append all columns name to the list if the value they contained is true
        if row[col]==True:
            trans.append(col)
    transactions.append(trans)

#build rules
rules= apriori(transactions, min_support=0.25, min_confidence=0.8, min_lift=1.10, min_length=2)
print('Below are rules extracted from the association rule mining')
for rule in rules:
    for item in rule.ordered_statistics:
        print(f"{','.join(item.items_base)} -> {','.join(item.items_add)}    support: {round(rule.support,2)}    " 
               f"confidence: {round(item.confidence,2)}    lift: {round(item.lift,2)}")