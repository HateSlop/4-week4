#!/usr/bin/env python
# coding: utf-8

# In[13]:


get_ipython().system('pip install -r ../../requirements.txt')


# In[15]:


import os
import import_ipynb
from openai import OpenAI
from build_vector_db import get_embedding
from chromadb import Client
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()
dbclient = chromadb.PersistentClient(path="./chroma_db")
collection = dbclient.get_or_create_collection("rag_collection")


# In[16]:


# query를 임베딩해 chroma에서 가장 유사도가 높은 top-k개의 문서 가져오는 함수 
def retrieve(query, top_k=3):
    query_embedding = get_embedding(query) # qeury에 대한 임베딩 생성
    # collection.query 함수로 저장된 문서 임베딩들 중에서
    # query임베딩과 가장 유사한 항목들 검색 
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    ) 
    # 이때 results에는 해당 query 임베딩에 대한 텍스트, 메타데이터, id등이 전부 포함됨 
    return results


# In[5]:


    # 프롬프트 작성
def generate_answer_with_context(query, top_k=129):
    results = retrieve(query, top_k) # retrieve 함수로 결과 얻기
    # top_k에 대한 documents와 metadatas 리스트로 추출
    found_docs = results["documents"][0] 
    print(f"\n[DEBUG] 검색된 데이터: {found_docs}")
    found_metadatas = results["metadatas"][0]

    context_texts = []
    for doc_text, meta in zip(found_docs, found_metadatas):
        context_texts.append(f"- 도서 정보: {doc_text}")
    context_str = "\n".join(context_texts)

    # [수정] 알라딘 도서 데이터에 특화된 페르소나 부여
    system_prompt = """
    당신은 알라딘 베스트셀러 데이터를 기반으로 답변하는 도서 전문 어시스턴트입니다.
    제공된 데이터는 [도서명], [URL], [가격], [평점]순서로 구성되어 있습니다.
    실제 예시: "모순, https://..., 11,700원, 9.1" 
    -> 제목: 모순 / 가격: 11,700 / 평점: 9.1 인 것입니다.

    지침:
1. 분석 범위: 제공된 모든 컨텍스트 데이터를 전수 조사하여 답변하세요. 임의로 상위 몇 개만 보고 판단하지 마세요.
2. 수치 비교: 
   - 가격: '원'과 ','를 제외한 순수 숫자 크기를 비교하세요.
   - 평점: 소수점 첫째 자리까지 정확히 비교하세요 (예: 10.0 > 9.9).
3. 속성 분석: '제목이 가장 긴 것'이나 '특정 단어가 포함된 것' 등 텍스트 속성에 대한 질문이 들어오면, 모든 제목의 글자 수나 패턴을 직접 확인한 뒤 답변하세요.
4. 답변 구성: 정답 도서의 [제목], [가격], [평점]을 명시하고, 반드시 해당 도서의 [URL]을 함께 제공하세요.
5. 보안 및 윤리: 데이터에 없는 책은 절대로 지어내지 마세요. 모르는 것은 모른다고 하세요."""

    user_prompt = f"""
    아래는 현재 베스트셀러 도서 목록의 일부입니다:
    {context_str}

    사용자 질문: {query}
    """

    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0 # 정보의 정확성을 위해 온도를 0으로 설정
    )

    return response.choices[0].message.content


# In[6]:


if __name__ == "__main__":
    print("📚 알라딘 베스트셀러 안내 챗봇입니다. (종료: quit)")
    while True:
        user_query = input("질문: ")
        if user_query.lower() == "quit":
            break

        # 1. RAG 기반 답변
        answer = generate_answer_with_context(user_query)
        print(f"\n=== [알라딘 챗봇 답변] ===\n{answer}\n")

