import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

credits=pd.read_csv("data_science_projects/tmdb_5000_credits.csv (1).zip")
df1=pd.read_csv("data_science_projects/tmdb_5000_movies.csv.zip")

print(df1.head(5))
print(credits.head(5))

print(df1.info())
print(credits.info())

print(df1.describe())
print(credits.describe())

print(df1.columns)
print(credits.columns)
#+===MERGE THE DATASETS=====
# as thier is no name as id in the credits so we have to change the name of the column #
df1= df1.merge(credits,on='title')
print(df1)
print(df1.shape)

print("MOVIES : \n",df1.isnull().sum()) #==== has some null values ======
print("CREDITS : \n",credits.isnull().sum())  #==== no null values =====

#====creating a new dataset using remaining columns ========
df1=df1[['movie_id','genres','title','release_date','overview','cast','crew','keywords']]
print(df1.shape)
print(df1.head(5))
print(df1.isnull().sum())
print(df1.info())
print(df1.dropna(inplace=True)) #=== removed missing values =====
print(df1.isnull().sum())
print(f"the genres are : \n{df1.genres[0]}")

#==== for genres =======
import ast
def genres1(obj):
    li1=[]
    for i in ast.literal_eval(obj):    #==== converts the string object into list ====
        li1.append(i['name'])
    return li1

df1['genres']=df1['genres'].apply(genres1)
print(df1['genres'])
print(df1.head(5))

#====== for keywords =====
print(f"the keywords are : \n{df1.keywords[0]}")
def keywords1(obj):
    li2=[]
    for i in ast.literal_eval(obj):
        li2.append(i['name'])
    return li2

df1['keywords']=df1['keywords'].apply(keywords1)
print(df1['keywords'])
print(df1.head(5))

#==== for cast ====
print(df1['cast'][0])
import ast

def cast1(obj):
    li3 = []
    for i in ast.literal_eval(obj)[:3]:
        li3.append(i['name'])
    return li3

df1['cast']=df1['cast'].apply(cast1)
print(f"\nThe cast : \n {df1['cast']}")
print(df1.head(2))

#==== for crew =====
print(df1['crew'][0])

def crew1(obj):
    li4=[]
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            li4.append(i['name'])
            break
    return li4

df1['crew']=df1['crew'].apply(crew1)
print(f"\nThe Director is : \n{df1['crew']}")
print(df1.head(5))

df1['overview']= df1['overview'].apply(lambda x: x.split())
print(df1['overview'][0])

#+====== we need to removd the space froom the genres, keywords,cast and crew so that the model do not mess up if by chance any 
#======= similar names appears+======
print("\n")
df1['genres']= df1['genres'].apply(lambda x:[i.replace(" ","")for i in x])
print(df1['genres'][0])
print("\n")
df1['keywords']= df1['keywords'].apply(lambda x:[i.replace(" ","")for i in x])
print(df1['keywords'][0])
print("\n")
df1['cast']= df1['cast'].apply(lambda x:[i.replace(" ","")for i in x])
print(df1['cast'][0])
print("\n")
df1['crew']= df1['crew'].apply(lambda x:[i.replace(" ","")for i in x])
print(df1['crew'][0])

#==== now we need to create a tag column ====
df1['tags']=df1['overview'] +df1['genres']+ df1['keywords'] + df1['cast']+ df1['crew']
print(df1['tags'][0])
print(df1.head(5))

#==== removing the un-necessary columns =====
df1.drop(columns=['overview','cast','crew','genres','keywords'],inplace=True)
print(df1.columns)
print(df1.head(5))

df1['tags']= df1['tags'].apply(lambda x : " ".join(x))
print(df1['tags'])
print(df1['tags'][0])
df1['tags']=df1['tags'].apply(lambda x : x.lower())
print(df1['tags'][0])

#==== performing vectorization =====
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=5000,stop_words='english')
vec=cv.fit_transform(df1['tags']).toarray()
print(vec)

import nltk
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()

def stem(text):
    y=[]

    for i in text.split():
        y.append(ps.stem(i))

    return " ".join(y)

df1['tags']=df1['tags'].apply(stem)
print(df1['tags'][0])

#=== consine function used to measure the similarity between each moive =====
from sklearn.metrics.pairwise import cosine_similarity
cs=cosine_similarity(vec)
print(cs)

#===== defining the main function... the recommend function which takes a movie name as input and returns 5 similar movies===

def recomend(movie):
    movie_index = df1[df1['title'] == movie].index[0]
    distances=cs[movie_index]
    movie_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x : x[1])[1:6]
    for i in movie_list:
        print(df1.iloc[i[0]].title)

re=recomend('Batman Begins')
print(re)






