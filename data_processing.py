# !pip install pandas emoji ftfy tqdm sklearn

import os, re, html
from typing import List, Optional

import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

try:
    import emoji as _emoji
    HAS_EMOJI = True
except Exception:
    HAS_EMOJI = False

try:
    from ftfy import fix_text as _fix_text
    HAS_FTFY = True
except Exception:
    HAS_FTFY = False

pd.set_option('display.max_colwidth', 200)

IN_CSV = 'data_askacademia/raw/comments_raw.csv'
OUT_DIR = 'data_askacademia/clean'
OUT_CSV = os.path.join(OUT_DIR, 'comments_clean.csv')
os.makedirs(OUT_DIR, exist_ok=True)
IN_CSV, OUT_CSV

def load_comments(csv_path: str) -> pd.DataFrame:
    """columns: post_id, comment_id, body, score, created_utc, created_iso, author, permalink"""
    df = pd.read_csv(csv_path)
    return df

def save_comments(df: pd.DataFrame, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False, encoding='utf-8')

def fix_unicode(text: str) -> str:
    if not isinstance(text, str):
        return ''
    if HAS_FTFY:
        return _fix_text(text)
    return text

def remove_html_tags(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = re.sub(r'<[^>]+>', ' ', text)
    return html.unescape(text)

def remove_urls(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'\bwww\.[^\s/]+(?:/[^\s]*)?', ' ', text)
    return text

def remove_emojis(text: str) -> str:
    if not isinstance(text, str):
        return ''
    if HAS_EMOJI:
        return _emoji.replace_emoji(text, replace='')
    return re.sub(r'[\U00010000-\U0010ffff]', '', text)

def remove_special_chars(text: str, keep_punct: str = ".,!?;:'\"()-") -> str:
    if not isinstance(text, str):
        return ''
    allowed = rf"[^0-9A-Za-z\s{re.escape(keep_punct)}]"
    text = re.sub(allowed, ' ', text)
    return text

def normalize_case(text: str, mode: str = 'lower') -> str:
    if not isinstance(text, str):
        return ''
    if mode == 'lower':
        return text.lower()
    if mode == 'upper':
        return text.upper()
    return text

def normalize_whitespace(text: str) -> str:
    if not isinstance(text, str):
        return ''
    return re.sub(r'\s+', ' ', text).strip()

def basic_clean_pipeline(text: str, case_mode: str = 'lower') -> str:
    t = fix_unicode(text)
    t = remove_html_tags(t)
    t = remove_urls(t)
    t = remove_emojis(t)
    t = remove_special_chars(t)
    t = normalize_case(t, mode=case_mode)
    t = normalize_whitespace(t)
    return t

def drop_missing(df: pd.DataFrame, text_col: str = 'body') -> pd.DataFrame:
    df = df.copy()
    df[text_col] = df[text_col].fillna('').astype(str)
    mask = df[text_col].str.strip().str.len() > 0
    return df[mask].reset_index(drop=True)

def drop_duplicates_df(df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
    df = df.copy()
    return df.drop_duplicates(subset=subset).reset_index(drop=True)

def tokenize_words_basic(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)

def tokenize_sentences_basic(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    t = normalize_whitespace(text)
    if not t:
        return []
    parts = re.split(r"(?<=[.!?])\s+", t)
    return [p for p in parts if p]

def tokenize_subwords(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    t = text.replace(' ', '')
    return [t[i:i+2] for i in range(len(t) - 1)] if len(t) > 1 else ([] if not t else [t])

def process_comments(
    in_csv: str,
    out_csv: str,
    case_mode: str = 'lower',
    min_len: int = 5,
    do_word_tokens: bool = True,
    do_sent_tokens: bool = True,
    do_subword_tokens: bool = False,
):
    df = load_comments(in_csv)
    print(f"Loaded: {len(df)} rows")

    # Drop empty body
    before = len(df)
    df = drop_missing(df, text_col='body')
    print(f"Drop missing/blank body: {before} -> {len(df)}")

    # 2) cleaning
    df['body_clean'] = df['body'].apply(lambda x: basic_clean_pipeline(x, case_mode=case_mode))

    # 3) drop short comments
    before = len(df)
    df = df[df['body_clean'].str.len() >= min_len].reset_index(drop=True)
    print(f"Filter short (<{min_len} chars): {before} -> {len(df)}")

    # 4) drop duplicates
    if 'comment_id' in df.columns:
        before = len(df)
        df = drop_duplicates_df(df, subset=['comment_id'])
        print(f"Drop duplicate by comment_id: {before} -> {len(df)}")
    before = len(df)
    df = drop_duplicates_df(df, subset=['body_clean'])
    print(f"Drop duplicate by body_clean: {before} -> {len(df)}")

    # 5) tokenization
    if do_word_tokens:
        df['tokens_word'] = df['body_clean'].apply(tokenize_words_basic)
    if do_sent_tokens:
        df['tokens_sent'] = df['body_clean'].apply(tokenize_sentences_basic)
    if do_subword_tokens:
        df['tokens_subword'] = df['body_clean'].apply(tokenize_subwords)

    # 6) word count
    if 'tokens_word' in df.columns:
        df['word_count'] = df['tokens_word'].apply(len)
    else:
        df['word_count'] = df['body_clean'].str.split().apply(len)

    save_comments(df, out_csv)
    print(f"Saved cleaned: {len(df)} rows -> {out_csv}")
    return df

df_clean = process_comments(
    in_csv=IN_CSV,
    out_csv=OUT_CSV,
    case_mode='lower',
    min_len=5,
    do_word_tokens=True,
    do_sent_tokens=False,
    do_subword_tokens=False,
)

# Save a summarized version: only keep tokenized column
df_res = df_clean.drop(columns=['post_id', 'comment_id', 'body', 'created_iso', 'author', 'permalink', 'body_clean', 'score', 'created_utc', 'word_count'])
save_comments(df_res, os.path.join(OUT_DIR, 'comments_clean_summary.csv'))
print(f"Saved summarized: {len(df_res)} rows -> {OUT_DIR}/comments_clean_summary.csv")

# Separate data into training, validation, and test sets
df_train,df_temp = train_test_split(df_res, test_size=0.2, random_state=42)
df_val, df_test = train_test_split(df_temp, test_size=0.75, random_state=42)
save_comments(df_train, os.path.join('data_askacademia','result', 'comments_train.csv'))
save_comments(df_val, os.path.join('data_askacademia','result', 'comments_val.csv'))
save_comments(df_test, os.path.join('data_askacademia','result', 'comments_test.csv'))
print(f"Train/Val/Test sizes: {len(df_train)}/{len(df_val)}/{len(df_test)}")