#!/usr/bin/env python
# coding: utf-8

# ### 1. 라이브러리 불러오기 및 DB 연결
# 챗봇 실행에 필요한 라이브러리를 불러오고, 앞서 생성한 Chroma DB 컬렉션에 연결한다.

# In[2]:


import os
from pathlib import Path
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# 지금 실행 중인 notebook 기준으로 chroma_db 경로 잡기
BASE_DIR = Path.cwd()
DB_PATH = BASE_DIR / "chroma_db"

print("현재 작업 폴더:", BASE_DIR)
print("DB 경로:", DB_PATH)

dbclient = chromadb.PersistentClient(path=str(DB_PATH))

# 컬렉션 이름 확인용
print("현재 컬렉션 목록:", [c.name for c in dbclient.list_collections()])

collection = dbclient.get_collection("rag_collection")

def get_embedding(text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


# ### 2. 관련 뉴스 제목 검색 함수 정의
# 사용자 질문을 임베딩한 뒤, 벡터 DB에서 가장 유사한 뉴스 제목 `top_k`개를 검색한다.

# In[3]:


def retrieve(query, top_k=3):
    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results


# ### 3. 검색 결과를 바탕으로 답변 생성
# 검색된 뉴스 제목들을 context로 묶고, 이를 GPT에 전달하여 최종 답변을 생성하는 함수를 정의한다.

# In[4]:


def generate_answer_with_context(query, top_k=3):
    # 1) query에 대해 벡터 DB에서 top_k개 문서 retrieval
    results = retrieve(query, top_k)

    found_docs = results["documents"][0]
    found_metadatas = results["metadatas"][0]

    if not found_docs:
        return "관련 문서를 찾지 못했습니다."

    # 2) retrieval된 문서들을 context로 묶기
    context_texts = []
    for doc_text, meta in zip(found_docs, found_metadatas):
        filename = meta.get("filename", "unknown")
        url = meta.get("url", "")
        context_texts.append(
            f"<<filename: {filename}>>\n"
            f"<<url: {url}>>\n"
            f"{doc_text}"
        )

    context_str = "\n\n".join(context_texts)

    # 3) GPT에 prompt 넣고 최종 답변 반환
    system_prompt = """
당신은 뉴스 제목 검색 결과만을 바탕으로 답변하는 어시스턴트입니다.

반드시 아래 원칙을 지키세요:
1. 제공된 뉴스 제목에 근거해서만 답변하세요.
2. 제목에 없는 세부 사실은 추측하지 마세요.
3. 기사 본문을 읽은 것처럼 단정하지 마세요.
4. 제목만으로 알 수 없는 내용은 "제목만으로는 정확한 정보를 알 수 없습니다"라고 답하세요.
5. 답변은 한국어로, 짧고 명확하게 작성하세요.
"""

    user_prompt = f"""아래는 검색된 뉴스 제목들입니다.

{context_str}

질문: {query}

위 뉴스 제목만 근거로 답변하세요.
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return response.choices[0].message.content


# ### 4. 질의응답 테스트
# 예시 질문을 입력해 검색된 뉴스 제목과 최종 답변이 정상적으로 출력되는지 확인한다.

# In[5]:


query = "오늘 뉴스에서 경제 관련 이슈가 뭐야?"

results = retrieve(query, top_k=3)

print("=== 검색된 문서 ===")
for i, (doc, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0]), start=1):
    print(f"[{i}] {doc}")
    print(meta)
    print()

answer = generate_answer_with_context(query, top_k=3)

print("=== 최종 답변 ===")
print(answer)

