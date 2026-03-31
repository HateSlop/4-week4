#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().system('pip install -r ../requirements.txt')


# In[1]:


def init_db(db_path="./chroma_db"):
    dbclient = chromadb.PersistentClient(path=db_path)
    try:
        dbclient.delete_collection(name="rag_collection")
    except:
        pass 

    collection = dbclient.create_collection(name="rag_collection")
    return dbclient, collection


# In[2]:


import os  # os를 가져와 파일 시스템 접근, 환경 변수 읽을 수 있음
from openai import OpenAI  # OpenAI의 api 사용 가능
import chromadb  # chromadb 라이브러리 쓸 수 있게 해줌
from chromadb.config import (
    Settings,
)  # Settings 클래스는 DB의 구성 옵션을 설정하는데 사용
from dotenv import load_dotenv  # 환경 변수를 로드하기 위함


# In[3]:


load_dotenv() 
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)


# In[5]:


# DB 초기화 함수
def init_db(db_path="./chroma_db"): # 현재 디렉토리 내의 chroma_db폴더 설정
    dbclient = chromadb.PersistentClient(path=db_path) # 지정 경로로 향하는 dbClient 생성
    # rag_collection이라는 데이터 컬렉션(모음집) 만듦
    # get_or_create옵션은 만약 해당 이름 컬렉션이 이미 존재하면 기존 컬렉션 쓰고 아님 만들고
    collection = dbclient.create_collection(name="rag_collection", get_or_create=True)
    return dbclient, collection


# In[7]:


# 텍스트 로딩 함수 
def load_text_files(folder_path):
    docs=[] # 텍스트 파일의 (파일명, 내용) 튜플들을 저장할 빈 리스트 생성
    for filename in os.listdir(folder_path): 
		    # 현재 폴더 경로와 파일 이름을 결합하여 파일의 전체 경로를 생성
        file_path = os.path.join(folder_path, filename) 
        if file_path.endswith(".txt"): # .txt 파일들을 처리하게 함
            with open(file_path, "r", encoding="utf-8") as f: # 읽기모드로 열고 인코딩
                text = f.read() # 파일 전체 내용을 읽어서 문자열로 저장
                docs.append((filename, text)) # (파일명, 내용) 튜플을 docs 리스트에 추가
    return docs # 모든 텍스트 파일의 (파일명, 내용) 튜플 리스트를 반환


# In[8]:


# 주어진 text를 임베딩 벡터로 변환하는 함수 
def get_embedding(text, model="text-embedding-3-large"):
		# 여기서 client는 앞서 초기화한 OpenAI 클라이언트
    response = client.embeddings.create(input=[text], model=model)
    embedding = response.data[0].embedding # 응답 객체의 data 리스트에서 embedding 필드 추출
    return embedding 


# In[9]:


def chunk_text_by_line(text):
    # 줄바꿈 기준으로 나누어 각 줄(책 한 권 정보)을 하나의 청크로 만듦
    lines = text.strip().split('\n')
    return [line.strip() for line in lines if line.strip()]


# In[10]:


# 1. DB 및 컬렉션 초기화
dbclient, collection = init_db("./chroma_db")

# 2. 데이터 로드 (source_data 폴더에 txt 파일이 있어야 함)
folder_path = "./source_data"
docs = load_text_files(folder_path)

if not docs:
    print("처리할 문서가 없습니다. 'source_data' 폴더에 알라딘 데이터를 넣어주세요.")
else:
    doc_id = 0
    for filename, text in docs:
        # 한 줄씩 자르기 실행
        chunks = chunk_text_by_line(text)
        print(f"파일 '{filename}'에서 {len(chunks)}개의 도서 정보를 찾았습니다.")

        for idx, chunk in enumerate(chunks):
            doc_id += 1
            embedding = get_embedding(chunk)

            # DB에 삽입
            collection.add(
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[{"filename": filename, "index": idx}],
                ids=[f"book_{doc_id}"]
            )
    print(f"성공! 총 {doc_id}개의 도서 정보가 벡터 DB에 저장되었습니다.")

