from bs4 import BeautifulSoup
import requests
import pandas as pd
import os

url = "https://news.naver.com/section/101"

response = requests.get(url)
html = response.text
soup = BeautifulSoup(html, "html.parser")

print(response.status_code)

tree = soup.select_one("li.sa_item")
tree

title_tag = tree.select_one("a.sa_text_title")
strong_tag = tree.select_one("strong.sa_text_strong")

link = title_tag["href"]
title = strong_tag.text.strip()

print(title, link)

lede_tag = tree.select_one("div.sa_text_lede")
summary = lede_tag.text.strip() if lede_tag else ""

print(summary)

response_detail = requests.get(link)
html_detail = response_detail.text
soup_detail = BeautifulSoup(html_detail, "html.parser")

article_title_tag = soup_detail.select_one("#title_area")
article_title = article_title_tag.text.strip() if article_title_tag else ""

print(article_title)

article_body_tag = soup_detail.select_one("#dic_area")
article_body = article_body_tag.text.strip() if article_body_tag else ""

print(article_body[:500])

trees = soup.select("li.sa_item")

for tree in trees[:10]:
    title_tag = tree.select_one("a.sa_text_title")
    strong_tag = tree.select_one("strong.sa_text_strong")
    lede_tag = tree.select_one("div.sa_text_lede")

    link = title_tag["href"] if title_tag else ""
    title = strong_tag.text.strip() if strong_tag else ""
    summary = lede_tag.text.strip() if lede_tag else ""

    print(title, link, summary)

data = []

trees = soup.select("li.sa_item")

for tree in trees[:10]:
    title_tag = tree.select_one("a.sa_text_title")
    strong_tag = tree.select_one("strong.sa_text_strong")
    lede_tag = tree.select_one("div.sa_text_lede")

    link = title_tag["href"] if title_tag else ""
    title = strong_tag.text.strip() if strong_tag else ""
    summary = lede_tag.text.strip() if lede_tag else ""

    if link == "":
        continue

    response_detail = requests.get(link)
    html_detail = response_detail.text
    soup_detail = BeautifulSoup(html_detail, "html.parser")

    article_title_tag = soup_detail.select_one("#title_area")
    article_body_tag = soup_detail.select_one("#dic_area")

    article_title = article_title_tag.text.strip() if article_title_tag else ""
    article_body = article_body_tag.text.strip() if article_body_tag else ""

    data.append([title, link, summary, article_title, article_body])

df = pd.DataFrame(
    data,
    columns=["headline", "link", "summary", "article_title", "article_body"]
)

os.makedirs("source_data", exist_ok=True)

with open("source_data/docs1.txt", "w", encoding="utf-8") as f:
    for i, row in df.iterrows():
        f.write(f"{i+1}번 기사\n\n")

        f.write("1. 헤드라인\n")
        f.write(f"{row['headline']}\n\n")

        f.write("2. 링크\n")
        f.write(f"{row['link']}\n\n")

        f.write("3. 요약\n")
        f.write(f"{row['summary']}\n\n")

        f.write("4. 기사 제목\n")
        f.write(f"{row['article_title']}\n\n")

        f.write("5. 기사 본문\n")
        f.write(f"{row['article_body']}\n\n")

        f.write("=" * 80 + "\n\n")

print("source_data/docs1.txt 저장 완료")