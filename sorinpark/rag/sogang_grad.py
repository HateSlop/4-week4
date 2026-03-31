import requests
from bs4 import BeautifulSoup
import os
import time

def crawl_sogang_all_tabs():
    base_url = "https://www.sogang.ac.kr/ko/menu-graduate?tab="
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    all_content = ""
    
    # 0, 1, 2번 탭을 순회
    for tab_id in range(3):
        url = f"{base_url}{tab_id}"
        print(f"📡 {tab_id}번 탭 수집 중: {url}")
        
        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            response.encoding = 'utf-8'
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 이미지에서 확인한 본문 영역 클래스 (혹은 더 상위인 main class="flex-1")
            content_area = soup.find('main', class_='flex-1')
            
            if content_area:
                text = content_area.get_text(separator='\n', strip=True)
                all_content += f"\n\n=== [탭 {tab_id}번 데이터 시작] ===\n\n"
                all_content += text
                print(f" {tab_id}번 탭 수집 완료")
            else:
                print(f" {tab_id}번 탭에서 본문을 찾지 못했습니다.")
            
            # 서버 부하 방지를 위해 잠깐 쉬어주는 매너 (0.5초)
            time.sleep(0.5)
            
        except Exception as e:
            print(f" {tab_id}번 탭 오류 발생: {e}")

    # 최종 결과 저장
    if all_content.strip():
        os.makedirs("./source_data", exist_ok=True)
        with open("./source_data/sogang_graduation_all.txt", "w", encoding="utf-8") as f:
            f.write(all_content)
        print(f"\n 모든 탭 수집 완료! 파일 저장됨: ./source_data/sogang_graduation_all.txt")
    else:
        print("\n 수집된 내용이 없습니다. 페이지 접근 방식을 확인하세요.")

if __name__ == "__main__":
    crawl_sogang_all_tabs()