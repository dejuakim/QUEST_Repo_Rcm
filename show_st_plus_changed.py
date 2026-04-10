import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import os
import joblib
# 사용자 정의 모델 및 예측 함수 불러오기
from autointmlp import AutoIntMLPModel, predict_model
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="AutoInt 영화 추천 시스템",
    page_icon="🎬",
    layout="wide", # 화면을 넓게 씁니다
    initial_sidebar_state="expanded"
)

# Streamlit 앱이 새로고침될 때마다 데이터를 다시 불러오는 것을 방지하고 
# 메모리에 한 번만 로드하여 속도를 높이는 캐싱 데코레이터
@st.cache_resource

def load_data():
    '''
    앱에서 보여줄 필요한 데이터를 가져오는 함수
    - 사용자, 영화, 평점 데이터를 가져오기
    - 앞서 저장된 모델도 불러오고 구현해두기
    '''
    # 파일 경로 설정
    project_path = os.path.abspath(os.getcwd()) # 현재 실행 중인 파일의 절대 경로를 가져오기
    data_dir_nm = 'data'
    movielens_dir_nm = 'ml-1m'
    model_dir_nm = 'model'

    data_path = f"{project_path}/{data_dir_nm}"
    model_path = f"{project_path}/{model_dir_nm}"

    # 모델 설정값 로드
    field_dims = np.load(f'{data_path}/field_dims.npy') # 각 범주형 피처의 고유값 개수 배열
    dropout= 0.4
    embed_dim= 16
    
    # 전처리된 데이터프레임 로드
    ratings_df = pd.read_csv(f'{data_path}/{movielens_dir_nm}/ratings_prepro.csv')
    movies_df = pd.read_csv(f'{data_path}/{movielens_dir_nm}/movies_prepro.csv')
    user_df = pd.read_csv(f'{data_path}/{movielens_dir_nm}/users_prepro.csv')

    # 모델 구조 정의 (객체 생성)
    model = AutoIntMLPModel(field_dims, embed_dim, att_layer_num=3, att_head_num=2, att_res=True, dnn_hidden_units=(32, 32), dnn_activation='relu',
                             l2_reg_dnn=0, l2_reg_embedding=1e-5, dnn_use_bn=False, dnn_dropout=dropout, init_std=0.0001)
    

    # 모델 초기화 (Build)
    model(tf.constant([[0] * len(field_dims)], dtype=tf.int64))

    # 학습된 가중치 및 인코더 로드
    model.load_weights(f'{model_path}/autoIntMLP_model_weights.weights.h5') 
    label_encoders = joblib.load(f'{data_path}/label_encoders.pkl')
    
    return user_df, movies_df, ratings_df, model, label_encoders


def get_user_seen_movies(ratings_df):
    '''
    사용자가 과거에 본 영화 리스트 가져오기
    '''
    # ratings_df에서 user_id를 기준으로 그룹화한 뒤
    # 해당 유저가 본 movie_id들을 하나의 리스트(list)로 묶어 데이터프레임으로 반환
    user_seen_movies = ratings_df.groupby('user_id')['movie_id'].apply(list).reset_index()
    return user_seen_movies

def get_user_non_seed_dict(movies_df, user_df, user_seen_movies):
    '''
    사용자가 보지 않았던 영화 리스트를 가져오기
    '''
    unique_movies = movies_df['movie_id'].unique()  # 전체 영화 ID 배열
    unique_users = user_df['user_id'].unique()  # 전체 사용자 ID 배열
    user_non_seen_dict = dict() # {user_id: [안 본 영화 리스트]} 형태를 저장할 빈 딕셔너리

    # 전체 유저를 한 명씩 순회하면서 계산
    for user in unique_users:
        # 특정 유저가 본 영화 리스트 추출
        user_seen_movie_list = user_seen_movies[user_seen_movies['user_id'] == user]['movie_id'].values[0]
        # 파이썬의 집합(set) 연산을 이용해 차집합(전체 영화 - 본 영화)을 구한 뒤 리스트로 변환
        user_non_seen_movie_list = list(set(unique_movies) - set(user_seen_movie_list))
        # 딕셔너리에 저장
        user_non_seen_dict[user] = user_non_seen_movie_list
        
    return user_non_seen_dict


def get_user_info(user_id):
    '''
    사용자 정보를 가져오기
    '''
    # users_df에서 입력받은 user_id와 일치하는 행만 필터링하여 반환
    return users_df[users_df['user_id'] == user_id]

def get_user_past_interactions(user_id):
    '''
    사용자 평점 데이터 중 4점 이상(선호했다는 정보)만 가져오기
    '''
    # 1. 입력받은 user_id와 일치하면서 rating(평점)이 4 이상인 행만 필터링
    # 2. 필터링된 결과에 movies_df를 'movie_id' 기준으로 병합(merge)하여 영화 상세 정보를 포함
    return ratings_df[ (ratings_df['user_id'] == user_id) & (ratings_df['rating'] >= 4)].merge(movies_df, on='movie_id')


def get_recom(user, user_non_seen_dict, user_df, movies_df, r_year, r_month, model, label_encoders):
    # 1. 특정 사용자가 보지 않은 영화 리스트 가져오기
    user_non_seen_movie = user_non_seen_dict.get(user)
    # 2. 안 본 영화 개수만큼 해당 user_id를 반복하여 리스트로 만들기
    user_id_list = [user for _ in range(len(user_non_seen_movie))]
    # 3. 입력된 연도(r_year)를 바탕으로 10년 단위의 연대(decade) 문자열을 생성
    r_decade = str(r_year - (r_year % 10)) + 's'
    # 4. 안 본 영화 ID 리스트를 데이터프레임으로 만들고, movies_df와 병합하여 영화의 장르 등의 피처 가져오기
    user_non_seen_movie = pd.merge(pd.DataFrame({'movie_id':user_non_seen_movie}), movies_df, on='movie_id')
    # 5. user_id 리스트를 데이터프레임으로 만들고, user_df와 병합하여 사용자의 성별, 직업 등의 피처 가져오기
    user_info = pd.merge(pd.DataFrame({'user_id':user_id_list}), user_df, on='user_id')
    # 6. Streamlit 화면에서 입력받은 추천 타겟 시점 변수들을 user_info에 추가
    user_info['rating_year'] = r_year
    user_info['rating_month'] = r_month
    user_info['rating_decade'] = r_decade
    # 7. 영화 피처와 사용자 피처를 열(column) 기준으로 나란히 합치기
    merge_data = pd.concat([user_non_seen_movie, user_info], axis=1)
    merge_data.fillna('no', inplace=True)   # 결측치가 발생하면 'no'라는 문자열로 채우기
    # 8. 모델 학습 시 사용했던 컬럼 순서와 동일하게 데이터프레임 컬럼 재배열
    merge_data = merge_data[['user_id', 'movie_id','movie_decade', 'movie_year', 'rating_year', 'rating_month', 'rating_decade', 'genre1','genre2', 'genre3', 'gender', 'age', 'occupation', 'zip']]
    # 9. LabelEncoder를 사용해 문자열 및 기존 ID들을 모델이 이해할 수 있는 0부터 시작하는 정수형 인덱스로 변환
    for col, le in label_encoders.items():
        merge_data[col] = le.fit_transform(merge_data[col])
    # 10. 생성된 데이터를 모델에 통과시켜 각 영화별 예측 점수를 구하고 점수가 높은 상위 10개 반환
    recom_top = predict_model(model, merge_data)
    # 11. 반환된 튜플(영화ID, 예측점수) 리스트에서 영화ID(r[0])만 추출하여 새로운 리스트 만들기
    recom_top = [r[0] for r in recom_top]
    # 12. 추출된 인덱스 형태의 영화 ID를 실제 원본 movie_id 수치형 데이터로 역변환(inverse_transform)
    origin_m_id = label_encoders['movie_id'].inverse_transform(recom_top)
    # 13. 원본 데이터프레임(movies_df)에서 추천된 movie_id를 포함하는 행들만 필터링하여 최종 반환
    return movies_df[movies_df['movie_id'].isin(origin_m_id)]


# ---------------------------------------------------------
# Streamlit 화면 구성 파트
# ---------------------------------------------------------

# 1. 커스텀 CSS 주입
# 배경을 검은색(#141414)으로, 제목을 넷플릭스 레드(#E50914)로 변경하고 카드 디자인을 설정합니다.
st.markdown("""
<style>
    /* 전체 배경색 및 기본 텍스트 색상 */
    .stApp {
        background-color: #141414;
        color: #FFFFFF;
    }
    
    /* 제목 및 헤더 텍스트 색상을 넷플릭스 레드로 변경 */
    h1, h2, h3 {
        color: #E50914 !important;
        font-weight: bold;
    }

    /* 입력창(Number Input)의 라벨 글자 색상을 흰색으로 변경 */
    .stNumberInput label {
        color: #FFFFFF !important;
        font-size: 16px;
        font-weight: 500;
    }

    /* 버튼 스타일 수정 */
    div.stButton > button {
        background-color: #E50914 !important;
        color: #FFFFFF !important;
        border-radius: 5px;
        font-weight: bold;
    }
    
    div.stButton > button:hover {
        background-color: #ff0a16 !important;
        color: #FFFFFF !important;
    }

    div.stButton > button:active {
        background-color: #b20710 !important;
        color: #FFFFFF !important;
    }

                    
    /* 영화 추천 결과 직사각형 카드 스타일 */
    .movie-card {
        background-color: #222222;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        border-left: 5px solid #E50914;
        box-shadow: 0 4px 8px rgba(0,0,0,0.5);
    }
    
    .movie-title {
        font-size: 20px;
        font-weight: bold;
        color: #FFFFFF;
        margin-bottom: 10px;
    }
    
    .movie-info {
        font-size: 14px;
        color: #B3B3B3;
        margin: 2px 0;
    }
</style>
""", unsafe_allow_html=True)

# 앞서 정의한 load_data() 및 데이터 처리 함수들을 실행하여 기본 데이터 변수를 메모리에 할당
users_df, movies_df, ratings_df, model, label_encoders = load_data()
user_seen_movies = get_user_seen_movies(ratings_df)
user_non_seen_dict = get_user_non_seed_dict(movies_df, users_df, user_seen_movies)

# 웹 페이지의 메인 타이틀
st.title("영화 추천 결과 살펴보기")

# 2. 사용자 입력 창을 가로 3열로 깔끔하게 배치
st.header("사용자 정보 입력")
col1, col2, col3 = st.columns(3)

with col1:
    user_id = st.number_input("사용자 ID", min_value=users_df['user_id'].min(), max_value=users_df['user_id'].max(), value=users_df['user_id'].min())
with col2:
    r_year = st.number_input("타겟 연도", min_value=ratings_df['rating_year'].min(), max_value=ratings_df['rating_year'].max(), value=ratings_df['rating_year'].min())
with col3:
    r_month = st.number_input("타겟 월", min_value=ratings_df['rating_month'].min(), max_value=ratings_df['rating_month'].max(), value=ratings_df['rating_month'].min())

st.markdown("<br>", unsafe_allow_html=True) # 여백 추가

# 3. 꽉 찬 추천 버튼
if st.button("맞춤 영화 추천받기", use_container_width=True):
    
    # 4. 분석 중일 때 스피너(로딩 애니메이션) 표시
    with st.spinner("사용자의 시청 취향을 분석 중입니다..."):
        # 모델 예측 함수 실행
        user_info = get_user_info(user_id)
        user_interactions = get_user_past_interactions(user_id)
        recommendations = get_recom(user_id, user_non_seen_dict, users_df, movies_df, r_year, r_month, model, label_encoders)
        
    st.success("취향 분석 완료! 맞춤 영화를 확인해 보세요.")
    
    # 5. 탭(Tabs) 기능으로 화면을 분리하여 스크롤 최소화
    tab1, tab2, tab3 = st.tabs(["당신을 위한 맞춤 영화", "과거 시청 이력", "내 정보"])
    
    # [탭 1] 추천 결과 (2열 직사각형 카드 형태)
    with tab1:
        st.subheader("Top 10 추천 영화")
        
        # 2열 컨테이너 생성 (모바일에서는 자동으로 1열로 세로 정렬됨)
        rec_cols = st.columns(2)
        
        # 추천된 영화 목록을 돌면서 카드를 생성 (인덱스를 리셋하여 순서대로 배치)
        for idx, row in recommendations.reset_index(drop=True).iterrows():
            # 짝수 인덱스는 왼쪽 열(0), 홀수 인덱스는 오른쪽 열(1)에 배치
            col_idx = idx % 2
            
            with rec_cols[col_idx]:
                # HTML과 CSS를 활용해 직사각형 카드 디자인 렌더링
                # (movies_df의 실제 컬럼명인 title이 있다고 가정했습니다. 필요시 수정해 주세요)
                st.markdown(f"""
                <div class="movie-card">
                    <div class="movie-title">🎥 {row.get('title', f'Movie ID: {row["movie_id"]}')}</div>
                    <p class="movie-info"><b>개봉 연도:</b> {row['movie_year']}년</p>
                    <p class="movie-info"><b>장르:</b> {row['genre1']} | {row['genre2']} | {row['genre3']}</p>
                </div>
                """, unsafe_allow_html=True)
                
    # [탭 2] 과거 시청 이력 (데이터 프레임)
    with tab2:
        st.subheader("평점 4점 이상 준 영화 목록")
        # 데이터 프레임을 화면 너비에 꽉 차게 렌더링
        st.dataframe(user_interactions, use_container_width=True)
        
    # [탭 3] 사용자 정보
    with tab3:
        st.subheader("기본 정보")
        st.dataframe(user_info, use_container_width=True)