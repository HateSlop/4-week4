#!/usr/bin/env python
# coding: utf-8

# In[2]:


import re
import json
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

URL = "https://news.naver.com/"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    )
}

SAVE_DIR = Path("./source_data")
SAVE_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_probable_headline(text: str) -> bool:
    if not text:
        return False
    if len(text) < 10 or len(text) > 90:
        return False

    blacklist = {
        "뉴스", "정치", "경제", "사회", "생활/문화", "세계", "IT/과학",
        "오피니언", "포토", "영상", "날씨", "전체 언론사", "언론사별",
        "랭킹뉴스", "구독", "더보기", "홈", "속보", "NAVER"
    }

    if text in blacklist:
        return False

    if text.endswith("더보기") or text.endswith("기사보기"):
        return False

    # 보통 제목처럼 보이는 텍스트만 남김
    if len(text.split()) < 2:
        return False

    return True


def score_anchor(a_tag, href: str, text: str) -> int:
    score = 0

    # 네이버 뉴스 도메인
    if "news.naver.com" in href or "n.news.naver.com" in href:
        score += 2

    # 기사 URL 패턴 우선
    if "/mnews/article/" in href or "/article/" in href:
        score += 6

    # sid가 붙은 기사형 링크 가산점
    if "sid=" in href:
        score += 1

    # class/id/name에 title/headline 계열 단어가 있으면 가산점
    attrs_text = " ".join(a_tag.get("class", [])) + " " + (a_tag.get("id") or "")
    attrs_text = attrs_text.lower()
    if "title" in attrs_text or "headline" in attrs_text:
        score += 2

    # 제목 길이가 적당하면 가산점
    if 15 <= len(text) <= 60:
        score += 2

    return score


def fetch_naver_news_titles(limit: int = 20):
    resp = requests.get(URL, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding

    soup = BeautifulSoup(resp.text, "html.parser")

    candidates = []
    seen = set()

    # 1차: 기사 URL 패턴이 명확한 앵커만 우선 수집
    for order, a in enumerate(soup.find_all("a", href=True)):
        raw_href = a.get("href", "").strip()
        href = urljoin(URL, raw_href)
        text = clean_text(a.get_text(" ", strip=True))

        if not is_probable_headline(text):
            continue

        if not (
            "news.naver.com" in href or
            "n.news.naver.com" in href
        ):
            continue

        if not (
            "/mnews/article/" in href or
            "/article/" in href
        ):
            continue

        key = (text, href)
        if key in seen:
            continue
        seen.add(key)

        candidates.append({
            "title": text,
            "url": href,
            "score": score_anchor(a, href, text),
            "order": order,
        })

    # 2차 fallback: 20개가 안 모이면 뉴스 도메인 내 제목형 앵커까지 확장
    if len(candidates) < limit:
        for order, a in enumerate(soup.find_all("a", href=True)):
            raw_href = a.get("href", "").strip()
            href = urljoin(URL, raw_href)
            text = clean_text(a.get_text(" ", strip=True))

            if not is_probable_headline(text):
                continue

            if not (
                "news.naver.com" in href or
                "n.news.naver.com" in href
            ):
                continue

            key = (text, href)
            if key in seen:
                continue
            seen.add(key)

            candidates.append({
                "title": text,
                "url": href,
                "score": score_anchor(a, href, text),
                "order": order + 100000,  # 1차 결과 우선
            })

    # 점수 높은 순 + 원래 문서 순서 보존
    candidates.sort(key=lambda x: (-x["score"], x["order"]))

    results = []
    used_titles = set()

    for item in candidates:
        # 같은 제목 중복 제거
        if item["title"] in used_titles:
            continue
        used_titles.add(item["title"])

        results.append({
            "title": item["title"],
            "url": item["url"],
        })

        if len(results) == limit:
            break

    return results


if __name__ == "__main__":
    titles = fetch_naver_news_titles(limit=20)

    print(f"수집된 기사 제목 수: {len(titles)}\n")
    for i, item in enumerate(titles, 1):
        print(f"{i:02d}. {item['title']}")
        print(f"    {item['url']}")

    out_path = SAVE_DIR / "naver_news_titles.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(titles, f, ensure_ascii=False, indent=2)

    print(f"\n저장 완료: {out_path}")


# In[3]:


import os
import json
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()

# OpenAI client
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# Chroma DB client
dbclient = chromadb.PersistentClient(path="./chroma_db")
collection_name = "rag_collection"


def get_embedding(text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def load_news_json(json_path="./source_data/naver_news_titles.json"):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def build_vector_db(json_path="./source_data/naver_news_titles.json"):
    data = load_news_json(json_path)

    # 기존 컬렉션 삭제 후 다시 생성
    try:
        dbclient.delete_collection(collection_name)
    except:
        pass

    collection = dbclient.get_or_create_collection(collection_name)

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for i, item in enumerate(data):
        # json 구조 대응
        # 1) {"title": "...", "url": "..."} 형태
        # 2) "제목 문자열" 형태
        if isinstance(item, dict):
            title = item.get("title", "").strip()
            url = item.get("url", "")
        else:
            title = str(item).strip()
            url = ""

        if not title:
            continue

        ids.append(f"news_{i}")
        documents.append(title)
        metadatas.append({
            "filename": "naver_news_titles.json",
            "source": "https://news.naver.com/",
            "url": url
        })
        embeddings.append(get_embedding(title))

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print(f"총 {len(documents)}개의 뉴스 제목이 Chroma DB에 저장되었습니다.")
    return collection


if __name__ == "__main__":
    build_vector_db()

