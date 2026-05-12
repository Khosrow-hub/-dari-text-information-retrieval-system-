import re
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Dari Text Search System",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<style>
body {
    font-family: Tahoma, Arial, sans-serif;
}

/* فقط متن‌ها راست‌چین شوند */
h1, h2, h3, h4, h5, h6, p, label, span {
    direction: rtl;
    text-align: right;
    font-family: Tahoma, Arial, sans-serif;
}

/* متن داخل بخش اصلی */
.block-container {
    direction: rtl;
    text-align: right;
}

/* متن‌های sidebar */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    direction: rtl;
    text-align: right;
}

/* خود ساختار sidebar دست نخورَد */
[data-testid="stSidebar"] {
    direction: ltr;
}

/* جدول‌ها */
[data-testid="stDataFrame"] {
    direction: rtl;
}

/* slider خراب نشود */
[data-testid="stSlider"] {
    direction: ltr !important;
}
</style>
""", unsafe_allow_html=True)

STOP_WORDS = [
    "از", "به", "در", "که", "و", "را", "با", "برای", "این", "آن",
    "است", "می", "شود", "شد", "گردد", "می‌شود", "می‌باشد",
    "یک", "یا", "هم", "نیز", "بر", "تا", "هر", "خود", "های",
    "ها", "باشد", "بود", "باشد", "کرد", "کند", "نموده", "نماید"
]


def normalize_text(text: str) -> str:
    text = str(text)

    replacements = {
        "ي": "ی",
        "ك": "ک",
        "ۀ": "ه",
        "ة": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
        "آ": "ا",
        "‌": " ",
        "ـ": "",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def remove_stopwords(text: str) -> str:
    words = text.split()
    filtered_words = [word for word in words if word not in STOP_WORDS]
    return " ".join(filtered_words)


def preprocess_text(text: str, use_stopwords: bool = True) -> str:
    text = normalize_text(text)
    if use_stopwords:
        text = remove_stopwords(text)
    return text


def simple_keyword_score(query: str, document: str) -> float:
    query_words = set(preprocess_text(query).split())
    document_words = set(preprocess_text(document).split())

    if not query_words:
        return 0.0

    matched_words = query_words.intersection(document_words)
    return len(matched_words) / len(query_words)


def load_dataset():
    try:
        df = pd.read_csv(
            "new_dataset.csv",
            encoding="utf-8-sig",
            engine="python"
        )
    except FileNotFoundError:
        try:
            df = pd.read_excel("new_dataset.xls")
        except Exception as e:
            st.error("فایل دیتاست پیدا نشد یا قابل خواندن نیست. فایل را با نام new_dataset.csv یا new_dataset.xls داخل فولدر پروژه بگذارید.")
            st.stop()

    df.columns = df.columns.str.strip().str.lower()

    if "headline" in df.columns and "content" in df.columns:
        df = df.rename(columns={
            "headline": "title",
            "content": "text"
        })
        df.insert(0, "id", range(1, len(df) + 1))

    elif "title" in df.columns and "text" in df.columns:
        if "id" not in df.columns:
            df.insert(0, "id", range(1, len(df) + 1))

    else:
        st.error("دیتاست باید ستون‌های headline و content یا ستون‌های title و text داشته باشد.")
        st.write("ستون‌های موجود در فایل:", list(df.columns))
        st.stop()

    df = df[["id", "title", "text"]]
    df = df.dropna(subset=["title", "text"])
    df["text"] = df["text"].astype(str)
    df["title"] = df["title"].astype(str)

    df["clean_text"] = df["text"].apply(lambda x: preprocess_text(x, True))

    return df

def build_tfidf_model(texts, ngram_range):
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=ngram_range
    )
    vectors = vectorizer.fit_transform(texts)
    return vectorizer, vectors


df = load_dataset()

st.title("سیستم جستجوی متون زبان دری")
st.write(
    "این سیستم با استفاده از روش‌های n-gram، TF-IDF، Vector Space Model و معیار Cosine "
    "میزان شباهت میان پرس‌وجوی کاربر و اسناد زبان دری را محاسبه و نتایج را رتبه‌بندی می‌نماید."
)

st.sidebar.header("تنظیمات سیستم")

method = st.sidebar.selectbox(
    "روش جستجو را انتخاب کنید:",
    [
        "روش پیشنهادی: n-gram + TF-IDF + Vector Space Model",
        "روش ساده: تطبیق مستقیم کلمات"
    ]
)

ngram_option = st.sidebar.selectbox(
    "نوع n-gram:",
    [
        "Unigram فقط",
        "Unigram + Bigram",
        "Unigram + Bigram + Trigram"
    ]
)

use_stopwords = st.sidebar.checkbox(
    "حذف توقف‌واژه‌ها",
    value=True
)

show_chart = st.sidebar.checkbox(
    "نمایش نمودار نتایج",
    value=True
)

top_k = st.sidebar.slider(
    "تعداد نتایج قابل نمایش:",
    min_value=1,
    max_value=len(df),
    value=5
)

if ngram_option == "Unigram فقط":
    ngram_range = (1, 1)
elif ngram_option == "Unigram + Bigram":
    ngram_range = (1, 2)
else:
    ngram_range = (1, 3)

query = st.text_input("پرس‌وجوی خود را وارد کنید:")

if st.button("جستجو"):
    if not query.strip():
        st.warning("لطفاً یک پرس‌وجو وارد کنید.")
    else:
        result_df = df.copy()

        result_df["processed_text"] = result_df["text"].apply(
            lambda x: preprocess_text(x, use_stopwords)
        )

        processed_query = preprocess_text(query, use_stopwords)

        if method == "روش پیشنهادی: n-gram + TF-IDF + Vector Space Model":
            vectorizer, document_vectors = build_tfidf_model(
                result_df["processed_text"],
                ngram_range
            )

            query_vector = vectorizer.transform([processed_query])
            scores = cosine_similarity(query_vector, document_vectors).flatten()
            result_df["score"] = scores

        else:
            result_df["score"] = result_df["text"].apply(
                lambda doc: simple_keyword_score(query, doc)
            )

        result_df = result_df.sort_values(by="score", ascending=False).head(top_k)

        st.subheader("نتایج جستجو")

        for _, row in result_df.iterrows():
            st.markdown(f"### {row['title']}")
            st.write(row["text"])
            st.write(f"امتیاز شباهت: {row['score']:.4f}")
            st.divider()

        result_df["query"] = query

        st.subheader("جدول نتایج")
        st.dataframe(
                result_df[["query", "id", "title", "score", "text"]],
                hide_index=True
)

        if show_chart:
            st.subheader("نمودار امتیاز شباهت نتایج")

            chart_data = result_df[["title", "score"]].set_index("title")

            st.bar_chart(chart_data)
        csv_result = result_df[["query", "id", "title", "score", "text"]].to_csv(index=False)

        st.download_button(
            label="دانلود نتایج به شکل CSV",
            data=csv_result,
            file_name="search_results.csv",
            mime="text/csv"
        )

st.subheader("مجموعهٔ معلومات مورد استفاده")
st.dataframe(
    df[["id", "title", "text"]],
    hide_index=True
)