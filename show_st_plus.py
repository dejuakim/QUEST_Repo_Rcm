import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import os
import joblib
# 사용자 정의 모델 및 예측 함수 불러오기
from autointmlp import AutoIntMLPModel, predict_model
from tensorflow.keras.models import load_model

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

# 앞서 정의한 load_data() 및 데이터 처리 함수들을 실행하여 기본 데이터 변수를 메모리에 할당
users_df, movies_df, ratings_df, model, label_encoders = load_data()
user_seen_movies = get_user_seen_movies(ratings_df)
user_non_seen_dict = get_user_non_seed_dict(movies_df, users_df, user_seen_movies)

# 웹 페이지의 메인 타이틀
st.title("영화 추천 결과 살펴보기")
# H2 크기의 소제목
st.header("사용자 정보를 넣어주세요.")

# 사용자 입력을 받는 숫자 입력 창 생성
user_id = st.number_input("사용자 ID 입력", min_value=users_df['user_id'].min(), max_value=users_df['user_id'].max(), value=users_df['user_id'].min())
r_year = st.number_input("추천 타겟 연도 입력", min_value=ratings_df['rating_year'].min(), max_value=ratings_df['rating_year'].max(), value=ratings_df['rating_year'].min())
r_month = st.number_input("추천 타겟 월 입력", min_value=ratings_df['rating_month'].min(), max_value=ratings_df['rating_month'].max(), value=ratings_df['rating_month'].min())
 

# "추천 결과 보기" 버튼이 클릭되었을 때(True가 반환되었을 때) 아래의 코드가 실행
if st.button("추천 결과 보기"):
    # 사용자 정보 출력 섹션
    st.write("사용자 기본 정보")
    user_info = get_user_info(user_id)
    st.dataframe(user_info)
    # 과거 시청 이력 출력 섹션
    st.write("샤용자가 과거에 봤던 이력(평점 4점 이상)")
    user_interactions = get_user_past_interactions(user_id)
    st.dataframe(user_interactions)
    # 최종 추천 결과 예측 및 출력 섹션
    st.write("추천 결과")
    recommendations = get_recom(user_id, user_non_seen_dict, users_df, movies_df, r_year, r_month, model, label_encoders)
    
    st.dataframe(recommendations)