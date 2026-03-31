#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[ ]:


import os
from openai import OpenAI
import chromadb
from dotenv import load_dotenv

# 환경 변수 및 DB 초기화
load_dotenv()
dbclient = chromadb.PersistentClient(path="./chroma_db_sogang")
collection = dbclient.get_or_create_collection("sogang_collection")

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

def get_embedding(text, model="text-embedding-3-large"):
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding


# In[ ]:




