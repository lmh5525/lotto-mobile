import streamlit as st
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 캐싱 설정
@st.cache_data(ttl=3600)
def get_pension_lottery_data(start_round=150, end_round=244):
    base_url = "https://dhlottery.co.kr/gameResult.do?method=win720&Round={}"
    data_list = []

    st.write("데이터 수집을 시작합니다...")
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_rounds = end_round - start_round + 1
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    for idx, round_no in enumerate(range(start_round, end_round + 1)):
        try:
            url = base_url.format(round_no)
            res = requests.get(url, headers=headers, timeout=5)
            soup = BeautifulSoup(res.content, 'html.parser')
            
            win_number_tag = soup.find('div', {'class': 'win720_num'})
            
            if win_number_tag:
                group_tag = win_number_tag.find('span', {'class': 'large'})
                if not group_tag:
                    group_tag = win_number_tag.find('strong')
                
                nums_tags = win_number_tag.find_all('li')
                
                if len(nums_tags) < 6:
                    all_spans = win_number_tag.find_all('span')
                    nums_tags = [s for s in all_spans if s.text.strip().isdigit()]
                    if len(nums_tags) >= 6:
                         nums_tags = nums_tags[-6:]

                if group_tag and len(nums_tags) >= 6:
                    group_text = group_tag.text.strip().replace('조', '').replace('span', '')
                    group = int(group_text)
                    nums = [int(tag.text.strip()) for tag in nums_tags]
                    row = [round_no, group] + nums
                    data_list.append(row)
            
        except Exception as e:
            print(f"Error {round_no}")
            
        progress_bar.progress((idx + 1) / total_rounds)
    
    status_text.text("수집 완료!")
    df = pd.DataFrame(data_list, columns=['회차', '조', 'No1', 'No2', 'No3', 'No4', 'No5', 'No6'])
    return df

def prepare_data(df, look_back):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[['조', 'No1', 'No2', 'No3', 'No4', 'No5', 'No6']].values)
    X, y = [], []
    for i in range(len(scaled_data) - look_back):
        X.append(scaled_data[i:i+look_back])
        y.append(scaled_data[i+look_back])
    return np.array(X), np.array(y), scaler

st.title("💰 연금복권 720+ 당첨 예측 AI")

df = get_pension_lottery_data()

if df is not None and not df.empty:
    st.write(f"총 {len(df)}개의 데이터 확보 완료")
    st.dataframe(df.tail())

    look_back = 15
    X, y, scaler = prepare_data(df, look_back)

    st.subheader("2. AI 모델 학습 중...")
    model = Sequential()
    model.add(LSTM(units=64, return_sequences=True, input_shape=(look_back, 7)))
    model.add(LSTM(units=32))
    model.add(Dense(7))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=50, batch_size=16, verbose=0)
    st.success("모델 학습 완료!")

    st.markdown("---")
    st.subheader("🤖 AI 예측 번호 생성")
    generate_count = st.slider("생성 개수", 3, 10, 5)

    if st.button("번호 생성 시작"):
        results = []
        with st.spinner("분석 중..."):
            for i in range(generate_count):
                last_val = df.iloc[-look_back:][['조', 'No1', 'No2', 'No3', 'No4', 'No5', 'No6']].values
                last_val_scaled = scaler.transform(last_val)
                last_val_seq = last_val_scaled.reshape(1, look_back, 7)
                
                prediction = model.predict(last_val_seq, verbose=0)
                final_nums = scaler.inverse_transform(prediction)[0]
                
                if generate_count > 1:
                    noise = np.random.normal(0, 0.6, size=final_nums.shape) 
                    final_nums = final_nums + noise
                
                final_nums = np.round(final_nums).astype(int)
                final_nums[0] = np.clip(final_nums[0], 1, 5)
                final_nums[1:] = np.clip(final_nums[1:], 0, 9)
                results.append(final_nums)

        result_df = pd.DataFrame(results, columns=['조', 'No1', 'No2', 'No3', 'No4', 'No5', 'No6'])
        result_df.index = result_df.index + 1
        st.dataframe(result_df)
        
        csv_data = result_df.to_csv().encode('utf-8-sig')
        st.download_button("결과 파일 다운로드", csv_data, 'AI_Lotto.csv', 'text/csv')
else:
    st.error("데이터 수집 실패")
