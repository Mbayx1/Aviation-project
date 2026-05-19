print("Answering question 7...")

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

#what factors are associated with accidents? We are going to answer this using k-means

df = pd.read_excel("Data/Flights_Incidents.xlsx")

df = df[["INCIDENT_MONTH", "TIME_OF_DAY", "STATE", "AIRCRAFT", "PHASE_OF_FLIGHT", "HEIGHT", "SKY", "PRECIPITATION"]]

df["INCIDENT_MONTH"] = df["INCIDENT_MONTH"].astype(str)

#print(df.isnull().sum())

#print((df.isnull().mean() * 100).sort_values(ascending=False))

#handle nulls for categorical, replace nulls with mode
df["PRECIPITATION"] = df["PRECIPITATION"].fillna(df["PRECIPITATION"].mode()[0])
df["SKY"] = df["SKY"].fillna(df["SKY"].mode()[0])
df["TIME_OF_DAY"] = df["TIME_OF_DAY"].fillna(df["TIME_OF_DAY"].mode()[0])
df["PHASE_OF_FLIGHT"] = df["PHASE_OF_FLIGHT"].fillna(df["PHASE_OF_FLIGHT"].mode()[0])

#handle nulls for quantitative replace with median
df["HEIGHT"] = df["HEIGHT"].fillna(df["HEIGHT"].median())

#use IQR method to handle anomalies

Q1 = df["HEIGHT"].quantile(0.25)
Q3 = df["HEIGHT"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_clean = df[(df["HEIGHT"] >= lower_bound) & (df["HEIGHT"] <= upper_bound)]

#print(df.dtypes)

df_clean = pd.get_dummies(df_clean, drop_first=True)
header= df_clean.columns
df_clean= normalize(df_clean)


#use elbow method (OLD)
#Find optimal K using elbow method
# SSE=[]
# for i in range(2,11):
#     model= KMeans(n_clusters=i, init='k-means++')
#     model.fit(df_clean)
#     SSE.append(model.inertia_)
# #Plot the graph to find optimal k
# plt.plot(range(2,11), SSE, marker='o')
# plt.xlabel("Number of Clusters")
# plt.ylabel('WCSS')
# plt.title("WCSS by number of clusters")
# plt.show()

#k means clustering with k=7
model = KMeans(n_clusters=7, init='k-means++')
model.fit(df_clean)

#Print the cluster center
pd.set_option('display.max_columns', None)
print('The cluster centers: ')
centers=pd.DataFrame(model.cluster_centers_, columns=header, index=['Center 1','Center 2','Center 3','Center 4','Center 5', 'Center 6', 'Center 7'])
print(centers.T)

#compute silhoette scores
# sil_scores = []
#
# K_values = range(2, 11)
#
# for k in K_values:
#     model = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
#     labels = model.fit_predict(df_clean)
#
#     score = silhouette_score(df_clean, labels)
#     sil_scores.append(score)
#
#     print(f"K={k}, Silhouette Score={score:.4f}")

#Print the within SSE
print(f'The within sum of squared errors is: {model.inertia_}')
print(f'The silhouette score is: {silhouette_score(df_clean,model.labels_)}')

#3D visualization of resulting clusters
plt.figure(figsize=(15,15))
ax = plt.axes(projection='3d')
plt.title("Cluster Assignments")

#Use PCA to reduce dimensionality to 3d
pca= PCA(n_components=3)
axis= pca.fit_transform(df)
ax.scatter3D(axis[:, 0], axis[:, 1], axis[:, 2],c=model.labels_)
plt.show()
