print("Answering question 5...")

import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score

#Read our dataset and concat the training set and the test set together to make the cleaning step easier
df= pd.concat([pd.read_csv('Data/Airline_Satisfaction_train.csv'), pd.read_csv('Data/Airline_Satisfaction_test.csv')])

#Drop useless columns
df= df.drop(columns=df.columns[[0,1,2,3,5,6,24]])
header=df.columns

#Replace missing values for Arrival Delay with 0
df['Arrival Delay in Minutes']= df['Arrival Delay in Minutes'].fillna(0)

#Normalize our data
df= normalize(df)


#Find optimal K using elbow method
SSE=[]
for i in range(2,11):
    model= KMeans(n_clusters=i, init='k-means++')
    model.fit(df)
    SSE.append(model.inertia_)

#Plot the graph to find optimal k
plt.plot(range(2,11), SSE, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel('WCSS')
plt.title("WCSS by number of clusters")
plt.show()

#Apply k means clustering
model = KMeans(n_clusters=5, init='k-means++')
model.fit(df)

#Print the cluster centers
print('The cluster centers: ')
centers=pd.DataFrame(model.cluster_centers_, columns=header, index=['Center 1','Center 2','Center 3','Center 4','Center 5'])
print(centers.T)

#Print the within SSE
print(f'The within sum of squared errors is: {model.inertia_}')
#Print the silhouette score
print(f'The silhouette score is: {silhouette_score(df, model.labels_)}')

#3D visualization of resulting clusters
plt.figure(figsize=(15,15))
ax = plt.axes(projection='3d')
plt.title("Cluster Assignments")

#Use PCA to reduce dimensionality to 3d
pca= PCA(n_components=3)
axis= pca.fit_transform(df)
ax.scatter3D(axis[:, 0], axis[:, 1], axis[:, 2],c=model.labels_)
plt.show()

