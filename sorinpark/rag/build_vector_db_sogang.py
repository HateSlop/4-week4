# %%
import os
from openai import OpenAI
import chromadb
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def init_db(db_path="./chroma_db_sogang"): 
    dbclient = chromadb.PersistentClient(path=db_path)
    collection = dbclient.get_or_create_collection(name="sogang_collection")
    return dbclient, collection

# %%
def chunk_sogang_text(text, chunk_size=600, chunk_overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap 
        if start >= len(text): break
    return chunks

def get_embedding(text, model="text-embedding-3-large"):
    return client.embeddings.create(input=[text], model=model).data[0].embedding

# %%
dbclient, collection = init_db("./chroma_db_sogang")

file_path = "./source_data/sogang_graduation_all.txt"

with open(file_path, "r", encoding="utf-8") as f:
    full_text = f.read()

# 데이터 쪼개기
chunks = chunk_sogang_text(full_text)
print(f"총 {len(chunks)}개의 데이터 조각(Chunk)이 생성되었습니다.")

# DB에 하나씩 넣기
for idx, chunk in enumerate(chunks):
    embedding = get_embedding(chunk)
    collection.add(
        documents=[chunk],
        embeddings=[embedding],
        metadatas=[{"source": "sogang_university"}],
        ids=[f"sogang_{idx}"]
    )

print(" 서강대 졸업요건 벡터 DB 구축 완료!")


