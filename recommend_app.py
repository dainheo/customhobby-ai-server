# ============================================================
# 📘 recommend_app.py (Seed Data + LightGBM 최종 완성형)
# Flask + LightGBM Multi-label 취미 추천 API
# - KNN 완전 제거
# - Seed Data 기반 학습
# - 40개 취미 MultiLabel 확률 기반 추천
# ============================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import lightgbm as lgb
import re
from sklearn.preprocessing import MultiLabelBinarizer

# ------------------------------------------------------------
# 1️⃣ Flask 설정
# ------------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ------------------------------------------------------------
# 2️⃣ Seed Data 불러오기
# ------------------------------------------------------------
CSV_PATH = "seed_survey_data.csv"
print(f"📂 Seed Data 로드 중... ({CSV_PATH})")
df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

# Seed Data 컬럼 → 모델용 컬럼명 매핑
df = df.rename(columns={
    "성별": "gender",
    "연령대": "age_group",
    "선호 장소": "preferred_place",
    "성향": "propensity",
    "하루 시간": "time_per_day",
    "활동 주기": "frequency",
    "취미 시간대": "hobby_time",
    "예산": "budget",
    "목적": "goal",
    "혼자/함께": "sociality",
    "추천 취미": "interest_hobbies"
})

# 설문 입력에서 사용할 특징 컬럼
FEATURE_COLUMNS = [
    "gender", "age_group", "preferred_place", "propensity",
    "time_per_day", "frequency", "hobby_time",
    "budget", "goal", "sociality"
]

# ------------------------------------------------------------
# 3️⃣ 다중 취미 라벨 처리
# ------------------------------------------------------------
def split_multi(cell):
    if pd.isna(cell):
        return []
    return [x.strip() for x in str(cell).split(",") if x.strip()]

df["interest_hobbies_list"] = df["interest_hobbies"].apply(split_multi)

# MultiLabelBinarizer로 취미 라벨 인코딩
mlb = MultiLabelBinarizer()
y_multi = mlb.fit_transform(df["interest_hobbies_list"])

HOBBY_LABELS = list(mlb.classes_)   # 취미 목록

# ------------------------------------------------------------
# 4️⃣ 범주형 변수 → 원핫 인코딩
# ------------------------------------------------------------
df_encoded = pd.get_dummies(df[FEATURE_COLUMNS])
X = df_encoded.values

# ------------------------------------------------------------
# 5️⃣ LightGBM 멀티라벨 모델 학습
# ------------------------------------------------------------
print("🚀 LightGBM 모델 학습 중... (40개 취미 확률 예측)")

lgb_models = {}
params = {
    "objective": "binary",
    "learning_rate": 0.06,
    "metric": "binary_logloss",
    "num_leaves": 31,
    "verbose": -1
}

# 각 취미에 대해 이진 분류 모델 40개 학습
for idx, hobby in enumerate(HOBBY_LABELS):
    y_label = y_multi[:, idx]
    train_data = lgb.Dataset(X, label=y_label)
    model = lgb.train(params, train_data, num_boost_round=150)
    lgb_models[hobby] = model

print("✅ LightGBM Multi-label 모델 학습 완료!")

# ------------------------------------------------------------
# 6️⃣ 입력값 정규화 (React → 모델 컬럼 맞추기)
# ------------------------------------------------------------
def normalize_input_value(key, value):

    mapping = {
        "age_group": {
            "10대": "10대",
            "20대 초·중반": "20대 초·중반",
            "20대 후반": "20대 후반",
            "30대": "30대",
            "40·50대 이상": "40·50대 이상",
        },
        "preferred_place": {
            "실내": "실내",
            "실외": "실외",
            "상관없음": "상관없음",
        },
        "propensity": {
            "창의적": "창의적",
            "활동적": "활동적",
            "정적인": "정적인",
            "사교적인": "사교적인",
        },
        "time_per_day": {
            "30분": "30분",
            "1시간": "1시간",
            "2시간": "2시간",
            "3시간 이상": "3시간 이상",
            "상관없음": "상관없음",
        },
        "frequency": {
            "매일": "매일",
            "주 2~3회": "주 2~3회",
            "주 1회": "주 1회",
            "월 2~3회": "월 2~3회",
            "가끔": "가끔",
        },
        "hobby_time": {
            "새벽": "새벽",
            "오전": "오전",
            "오후": "오후",
            "저녁": "저녁",
            "상관없음": "상관없음",
        },
        "budget": {
            "무예산 (0원)": "무예산 (0원)",
            "저예산 (~5만원)": "저예산 (~5만원)",
            "중간 (5~15만원)": "중간 (5~15만원)",
            "고예산 (15만원~)": "고예산 (15만원~)",
            "상관없음": "상관없음",
        },
        "goal": {
            "스트레스 해소": "스트레스 해소",
            "자기계발": "자기계발",
            "사회적 교류": "사회적 교류",
            "건강관리": "건강관리",
        },
        "sociality": {
            "혼자": "혼자",
            "함께": "함께",
            "상관없음": "상관없음",
        },
    }

    return mapping.get(key, {}).get(value, value)

# ------------------------------------------------------------
# 7️⃣ 추천 함수
# ------------------------------------------------------------
def recommend_hobbies_lgbm(user_answers, top_n=5):

    # 1) 입력값 → DataFrame
    user_df = pd.DataFrame([user_answers])

    # 2) Seed Data와 동일하게 원핫 인코딩
    user_encoded = pd.get_dummies(user_df)
    user_encoded = user_encoded.reindex(columns=df_encoded.columns, fill_value=0)
    X_new = user_encoded.values

    # 3) 취미별 확률 계산
    hobby_probs = {}
    for hobby in HOBBY_LABELS:
        prob = lgb_models[hobby].predict(X_new)[0]
        hobby_probs[hobby] = round(float(prob), 4)

    # 4) 확률 상위 N개
    sorted_hobbies = sorted(hobby_probs.items(), key=lambda x: x[1], reverse=True)
    return sorted_hobbies[:top_n]

# ------------------------------------------------------------
# 8️⃣ API Routing
# ------------------------------------------------------------
@app.route("/")
def home():
    return "🎯 LightGBM SeedData 기반 취미 추천 API 작동 중!"


@app.route("/recommend", methods=["POST"])
def recommend():
    try:
        user_data = request.get_json()
        print("📥 입력값:", user_data)

        if not user_data:
            return jsonify({"recommended_hobbies": []})

        # 입력값 정규화
        normalized = {k: normalize_input_value(k, v) for k, v in user_data.items()}

        # 추천 실행
        recs = recommend_hobbies_lgbm(normalized, top_n=5)

        hobby_names = [h[0] for h in recs]
        hobby_probs = [h[1] for h in recs]

        print("🎯 최종 추천:", hobby_names)

        return jsonify({
            "recommended_hobbies": hobby_names,
            "probabilities": hobby_probs
        })

    except Exception as e:
        print("❌ 오류:", e)
        return jsonify({"error": str(e)}), 500

# ------------------------------------------------------------
# 🚀 서버 실행
# ------------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Flask + LightGBM SeedData 취미 추천 서버 시작!")
    app.run(host="0.0.0.0", port=5000)
