"""Core NLP & Conversational Intelligence Engine for WhatsApp Group Chats."""

from __future__ import annotations

import html
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .parser import ParsedChat, ParsedMessage

_URL_RE = re.compile(r"https?://[^\s<>\"{}|\\^`\[\]]+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@([A-Za-z0-9_.-]+)")
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{1,}")

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
    "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what",
    "what's", "when", "when's", "where", "where's", "which", "while", "who",
    "who's", "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you",
    "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves",
    # WhatsApp / chat specific noise
    "media", "omitted", "message", "deleted", "edited", "image", "video", "audio",
    "sticker", "document", "gif", "http", "https", "www", "com", "org", "net",
    "yeah", "yep", "yup", "okay", "ok", "okk", "lol", "lmao", "haha", "hahaha",
    "bro", "dude", "guys", "folks", "everyone", "anyone", "hey", "hi", "hello",
    "morning", "night", "good", "just", "like", "got", "get", "going", "really",
    "also", "now", "one", "will", "let", "know", "see", "much", "well", "still",
    "right", "yes", "noo", "oh", "omg", "wait", "uh", "um", "mins", "min", "today",
    "tomorrow", "yesterday", "already", "actually", "literally", "basically",
}

TFIDF_STOPWORDS = [w for w in STOPWORDS if "'" not in w]

# VADER-inspired polarity lexicon tailored for modern & WhatsApp conversations
SENTIMENT_LEXICON: Dict[str, float] = {
    # Strong positive
    "amazing": 2.9, "awesome": 2.8, "brilliant": 2.8, "excellent": 2.8,
    "fantastic": 2.9, "wonderful": 2.8, "outstanding": 2.9, "phenomenal": 2.9,
    "congratulations": 3.0, "congrats": 2.8, "celebrate": 2.4, "celebration": 2.5,
    "won": 2.6, "win": 2.5, "winner": 2.6, "victory": 2.6, "proud": 2.5,
    "love": 2.7, "loved": 2.7, "loving": 2.6, "favorite": 2.2, "best": 2.7,
    "perfect": 2.7, "stunning": 2.6, "incredible": 2.7, "legend": 2.4,
    "grateful": 2.5, "blessed": 2.4, "excited": 2.4, "thrilled": 2.7,
    "happy": 2.5, "happier": 2.5, "joy": 2.6, "woohoo": 2.6, "yay": 2.4,
    "rock": 1.8, "crush": 1.8, "magic": 2.1, "milestone": 2.0,
    # Moderate positive
    "good": 1.8, "great": 2.3, "nice": 1.7, "clean": 1.7, "cool": 1.7,
    "super": 2.0, "clear": 1.5, "productive": 2.0, "encouraging": 2.1,
    "confident": 2.0, "solid": 1.8, "fast": 1.5, "faster": 1.7, "smooth": 1.8,
    "thanks": 1.9, "thank": 1.9, "helpful": 2.0, "glad": 1.9, "welcome": 1.6,
    "succeeded": 2.2, "success": 2.3, "fixed": 1.8, "passing": 1.7, "green": 1.4,
    "ready": 1.3, "improve": 1.6, "improved": 1.8, "treat": 1.7, "party": 2.0,
    "fun": 2.0, "enjoy": 2.0, "enjoyed": 2.1, "neat": 1.6, "smart": 1.8,
    "impressive": 2.2, "definitely": 1.1, "haha": 1.2, "lol": 1.1, "phew": 1.2,
    "whew": 1.3, "appreciate": 2.1, "support": 1.5, "safe": 1.4, "agree": 1.3,
    "agreed": 1.4, "interesting": 1.5, "insightful": 2.0, "resolved": 1.7,
    # Moderate negative
    "bad": -2.0, "worse": -2.4, "worst": -2.9, "terrible": -2.8, "awful": -2.8,
    "horrible": -2.8, "hate": -2.7, "hated": -2.6, "angry": -2.4, "furious": -2.7,
    "annoying": -2.1, "annoyed": -2.0, "frustrating": -2.3, "frustrated": -2.3,
    "broken": -2.2, "break": -1.6, "breaking": -1.7, "bug": -1.7, "bugs": -1.8,
    "error": -1.8, "errors": -1.8, "fail": -2.2, "failed": -2.3, "failing": -2.2,
    "crash": -2.2, "crashed": -2.3, "stuck": -1.8, "timeout": -1.8, "issue": -1.4,
    "issues": -1.5, "problem": -1.6, "problems": -1.7, "blocker": -1.9, "blockers": -1.9,
    "sad": -2.3, "unhappy": -2.2, "disappointed": -2.3, "worried": -1.9, "panic": -2.2,
    "sorry": -1.2, "oops": -0.9, "silly": -1.1, "wrong": -1.6, "missed": -1.5,
    "delay": -1.6, "delayed": -1.7, "slow": -1.5, "garbage": -2.4, "trash": -2.4,
    "ugh": -1.8, "weird": -1.1, "overlapping": -1.3, "expired": -1.5, "kill": -1.5,
    "killing": -1.4, "spike": -0.9, "traffic": -1.1, "noise": -1.2, "hard": -0.8,
    "difficult": -1.4, "confusing": -1.6, "confused": -1.5, "late": -1.0,
}

EMOJI_SENTIMENT: Dict[str, float] = {
    "❤️": 2.4, "😍": 2.4, "🥳": 2.6, "🎉": 2.5, "🏆": 2.6, "🔥": 2.0,
    "🚀": 2.1, "🙌": 2.1, "🙏": 1.8, "👏": 2.2, "😄": 2.0, "😊": 2.0,
    "😁": 2.0, "😂": 1.8, "🤣": 1.9, "👍": 1.7, "✨": 1.8, "💪": 1.9,
    "☕": 0.9, "🍕": 1.2, "😅": 0.5, "🌙": 0.4,
    "😭": -1.8, "😢": -2.0, "😞": -2.1, "😟": -1.9, "😤": -2.1, "😡": -2.6,
    "😠": -2.5, "😩": -2.0, "😫": -2.0, "💔": -2.4, "👎": -2.0, "🤬": -2.8,
    "😰": -1.8, "😱": -1.2,
}

NEGATIONS = {
    "not", "no", "never", "neither", "nobody", "none", "nothing", "nowhere",
    "don't", "dont", "doesn't", "doesnt", "didn't", "didnt", "won't", "wont",
    "can't", "cant", "cannot", "couldn't", "couldnt", "shouldn't", "wouldn't",
    "isn't", "isnt", "aren't", "arent", "wasn't", "weren't", "hardly", "barely",
}

BOOSTERS: Dict[str, float] = {
    "very": 0.35, "super": 0.45, "so": 0.3, "really": 0.3, "extremely": 0.5,
    "incredibly": 0.5, "totally": 0.35, "absolutely": 0.45, "truly": 0.35,
    "too": 0.25, "quite": 0.2, "highly": 0.35, "much": 0.2,
    "slightly": -0.3, "somewhat": -0.25, "kind": -0.2, "little": -0.2,
}

EMOTION_LEXICON: Dict[str, Dict[str, float]] = {
    "Joy": {
        "happy": 2.0, "love": 2.0, "loved": 2.0, "haha": 1.5, "lol": 1.3,
        "fun": 1.8, "enjoy": 1.7, "great": 1.3, "best": 1.5, "proud": 1.7,
        "pizza": 1.2, "dinner": 1.2, "treat": 1.5, "good": 1.0, "nice": 1.2,
        "😄": 2.0, "😂": 1.8, "🤣": 1.8, "❤️": 2.0, "😍": 2.0, "🥳": 2.2, "😊": 1.8,
    },
    "Excitement": {
        "excited": 2.3, "awesome": 1.8, "woohoo": 2.4, "omg": 1.8, "won": 2.2,
        "congratulations": 2.2, "congrats": 2.0, "launch": 1.6, "rollout": 1.5,
        "milestone": 1.8, "crush": 1.6, "magic": 1.6, "stunning": 1.6, "huge": 1.5,
        "🚀": 2.2, "🔥": 2.0, "🎉": 2.2, "🏆": 2.2, "💪": 1.8, "✨": 1.5,
    },
    "Gratitude": {
        "thanks": 2.4, "thank": 2.4, "grateful": 2.5, "appreciate": 2.2,
        "welcome": 1.3, "legend": 1.6, "helpful": 1.7, "saving": 1.4,
        "🙏": 2.3, "🙌": 2.0, "👏": 1.8,
    },
    "Curiosity": {
        "how": 1.1, "why": 1.1, "what": 1.0, "when": 0.9, "who": 0.9,
        "anyone": 1.2, "question": 1.6, "thoughts": 1.5, "check": 1.0,
        "investigating": 1.4, "poll": 1.4, "wonder": 1.5, "🤔": 2.0, "🧐": 1.8,
    },
    "Frustration": {
        "ugh": 2.2, "stuck": 1.8, "failed": 2.0, "fail": 1.9, "broken": 2.0,
        "bug": 1.6, "error": 1.6, "terrible": 2.2, "worst": 2.2, "hate": 2.2,
        "traffic": 1.4, "garbage": 2.1, "timeout": 1.8, "blocker": 1.6, "angry": 2.2,
        "😡": 2.4, "😤": 2.2, "😩": 2.0, "🤬": 2.5, "👎": 1.8,
    },
    "Sadness": {
        "sad": 2.4, "sorry": 1.5, "worried": 1.9, "disappointed": 2.2,
        "panic": 1.8, "silly": 1.3, "oops": 1.2, "missed": 1.6, "wrong": 1.4,
        "😭": 1.8, "😞": 2.2, "😟": 2.0, "😢": 2.3, "💔": 2.4,
    },
}

CHRONOTYPE_LABELS = [
    ("Early Bird", range(5, 12)),
    ("Daytime Catalyst", range(12, 18)),
    ("Evening Regular", range(18, 22)),
    ("Night Owl", (22, 23, 0, 1, 2, 3, 4)),
]


def _score_sentiment(text: str, emojis: List[str], is_media: bool, is_deleted: bool) -> Tuple[float, str]:
    """Compute VADER-inspired compound polarity in [-1.0, 1.0] and label."""
    if is_media or is_deleted or not text.strip():
        return 0.0, "Neutral"

    cleaned = _URL_RE.sub("", text)
    raw_tokens = re.findall(r"[A-Za-z']+|[!?]+", cleaned)
    sentiments: List[float] = []

    for i, tok in enumerate(raw_tokens):
        low = tok.lower()
        if low in SENTIMENT_LEXICON:
            val = SENTIMENT_LEXICON[low]
            # ALL-CAPS emphasis (ignoring single-letter I)
            if len(tok) > 2 and tok.isupper():
                val += 0.6 if val > 0 else -0.6

            # Inspect up to 3 preceding tokens for boosters & negations
            for back in range(1, min(4, i + 1)):
                prev = raw_tokens[i - back].lower()
                damp = 1.0 if back == 1 else (0.8 if back == 2 else 0.6)
                if prev in BOOSTERS:
                    delta = BOOSTERS[prev] * damp
                    val += delta if val > 0 else -delta
                if prev in NEGATIONS:
                    val *= -0.74
            sentiments.append(val)

    for em in emojis:
        if em in EMOJI_SENTIMENT:
            sentiments.append(EMOJI_SENTIMENT[em])

    if not sentiments:
        return 0.0, "Neutral"

    total = sum(sentiments)
    excl_count = min(text.count("!"), 4)
    if excl_count > 0:
        total += (0.25 * excl_count) * (1 if total >= 0 else -1)

    compound = total / math.sqrt(total * total + 15.0)
    compound = round(max(-1.0, min(1.0, compound)), 4)
    if compound >= 0.12:
        label = "Positive"
    elif compound <= -0.12:
        label = "Negative"
    else:
        label = "Neutral"
    return compound, label


def _detect_emotion(text: str, emojis: List[str], is_question: bool, is_media: bool, is_deleted: bool) -> str:
    """Classify dominant emotion among 6 categories or Neutral."""
    if is_media or is_deleted or not text.strip():
        return "Neutral"

    scores: Dict[str, float] = {k: 0.0 for k in EMOTION_LEXICON}
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", _URL_RE.sub("", text))]

    for emotion, lex in EMOTION_LEXICON.items():
        for w in words:
            if w in lex:
                scores[emotion] += lex[w]
        for em in emojis:
            if em in lex:
                scores[emotion] += lex[em]

    if is_question:
        scores["Curiosity"] += 1.4

    # Note: crying emoji alongside celebration keywords like congrats/omg should lean Excitement/Joy
    if scores["Excitement"] > 2.0 and "😭" in emojis and scores["Sadness"] <= 2.0:
        scores["Sadness"] = max(0.0, scores["Sadness"] - 1.5)

    best_emotion, best_score = max(scores.items(), key=lambda kv: kv[1])
    return best_emotion if best_score >= 1.1 else "Neutral"


def _tokenize_for_nlp(text: str) -> List[str]:
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    tokens = []
    for tok in _TOKEN_RE.findall(cleaned.lower()):
        if tok not in STOPWORDS and len(tok) >= 3:
            tokens.append(tok)
    return tokens


def _fit_topics(
    messages: List[ParsedMessage],
    doc_texts: List[str],
    doc_indices: List[int],
) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
    """Run TF-IDF + NMF topic modeling and assign topics to messages."""
    valid_pairs = [(idx, txt) for idx, txt in zip(doc_indices, doc_texts) if len(_tokenize_for_nlp(txt)) >= 2]
    if len(valid_pairs) < 4:
        return [], {}

    v_indices, v_texts = zip(*valid_pairs)
    min_df = 2 if len(v_texts) >= 18 else 1
    vectorizer = TfidfVectorizer(
        max_features=700,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.88,
        stop_words=TFIDF_STOPWORDS,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
    )
    try:
        tfidf = vectorizer.fit_transform(v_texts)
    except ValueError:
        return [], {}

    if tfidf.shape[1] < 3:
        return [], {}

    n_topics = min(6, max(2, len(v_texts) // 9), tfidf.shape[1])
    model = NMF(n_components=n_topics, random_state=42, init="nndsvda", max_iter=300)
    W = model.fit_transform(tfidf)
    H = model.components_
    feature_names = vectorizer.get_feature_names_out()

    msg_topic_map: Dict[int, int] = {}
    topic_docs: Dict[int, List[Tuple[int, float]]] = defaultdict(list)

    for row_i, msg_idx in enumerate(v_indices):
        row = W[row_i]
        best_t = int(np.argmax(row))
        best_weight = float(row[best_t])
        if best_weight > 0.0:
            msg_topic_map[msg_idx] = best_t
            topic_docs[best_t].append((msg_idx, best_weight))

    topics_out: List[Dict[str, Any]] = []
    total_assigned = max(1, len(msg_topic_map))

    for t_idx in range(n_topics):
        comp = H[t_idx]
        top_feat_ids = comp.argsort()[::-1][:10]
        keywords = []
        seen_roots = set()
        for fid in top_feat_ids:
            term = str(feature_names[fid])
            weight = float(comp[fid])
            if weight <= 0:
                continue
            # Avoid redundant bigram/unigram duplication in label
            keywords.append({"term": term, "weight": round(weight, 3)})
            if len(keywords) >= 6:
                break

        if not keywords:
            continue

        label_terms = []
        for kw in keywords:
            parts = kw["term"].split()
            if not any(p in seen_roots for p in parts):
                label_terms.append(kw["term"].title())
                seen_roots.update(parts)
            if len(label_terms) >= 3:
                break
        title = " • ".join(label_terms) if label_terms else f"Topic {t_idx + 1}"

        assigned = sorted(topic_docs.get(t_idx, []), key=lambda x: -x[1])
        rep_samples = [
            {
                "index": idx,
                "sender": messages[idx].sender,
                "text": messages[idx].text[:180],
                "timestamp": messages[idx].timestamp.isoformat(),
            }
            for idx, _ in assigned[:3]
        ]

        topics_out.append(
            {
                "id": t_idx,
                "title": title,
                "message_count": len(assigned),
                "share_pct": round(100.0 * len(assigned) / total_assigned, 1),
                "keywords": keywords,
                "sample_messages": rep_samples,
            }
        )

    topics_out.sort(key=lambda t: -t["message_count"])
    return topics_out, msg_topic_map


def _compute_ngrams_and_wordcloud(
    clean_token_lists: List[List[str]],
    doc_texts: List[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract word cloud (TF-IDF + freq blended), top bigrams, and top trigrams."""
    word_freq = Counter(tok for tokens in clean_token_lists for tok in tokens)
    bigram_freq: Counter[str] = Counter()
    trigram_freq: Counter[str] = Counter()

    for tokens in clean_token_lists:
        for i in range(len(tokens) - 1):
            if tokens[i] != tokens[i + 1]:
                bigram_freq[f"{tokens[i]} {tokens[i + 1]}"] += 1
        for i in range(len(tokens) - 2):
            if len({tokens[i], tokens[i + 1], tokens[i + 2]}) > 1:
                trigram_freq[f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}"] += 1

    # Blend frequency with TF-IDF importance for word cloud
    tfidf_scores: Dict[str, float] = {}
    non_empty = [t for t in doc_texts if t.strip()]
    if len(non_empty) >= 2:
        vec = TfidfVectorizer(
            max_features=300,
            stop_words=TFIDF_STOPWORDS,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
        )
        try:
            mat = vec.fit_transform(non_empty)
            means = np.asarray(mat.mean(axis=0)).ravel()
            for term, score in zip(vec.get_feature_names_out(), means):
                tfidf_scores[str(term)] = float(score)
        except ValueError:
            pass

    wordcloud = []
    for term, count in word_freq.most_common(45):
        score = tfidf_scores.get(term, 0.0) * 100 + count
        wordcloud.append({"term": term, "count": count, "score": round(score, 2)})
    wordcloud.sort(key=lambda x: -x["score"])

    bigrams = [{"term": k, "count": v} for k, v in bigram_freq.most_common(15)]
    trigrams = [{"term": k, "count": v} for k, v in trigram_freq.most_common(10)]
    return wordcloud[:45], bigrams, trigrams


def _compute_signature_words(
    sender_tokens: Dict[str, Counter[str]],
    global_tokens: Counter[str],
    top_k: int = 5,
) -> Dict[str, List[str]]:
    """Find distinctive words per participant using smoothed log-odds ratio."""
    total_global = sum(global_tokens.values()) or 1
    vocab_size = len(global_tokens) or 1
    signatures: Dict[str, List[str]] = {}

    for sender, counts in sender_tokens.items():
        total_sender = sum(counts.values())
        if total_sender < 5:
            signatures[sender] = [w for w, _ in counts.most_common(top_k)]
            continue
        scored = []
        for word, c_s in counts.items():
            if c_s < 2 and total_sender > 25:
                continue
            c_other = global_tokens[word] - c_s
            total_other = max(1, total_global - total_sender)
            p_s = (c_s + 1.0) / (total_sender + vocab_size * 0.1)
            p_o = (c_other + 1.0) / (total_other + vocab_size * 0.1)
            log_odds = math.log(p_s / p_o)
            if log_odds > 0.15:
                scored.append((word, log_odds * math.log1p(c_s)))
        scored.sort(key=lambda x: -x[1])
        signatures[sender] = [w for w, _ in scored[:top_k]] or [w for w, _ in counts.most_common(top_k)]

    return signatures


def _match_mention(mention: str, participants: List[str]) -> Optional[str]:
    low = mention.lower()
    for p in participants:
        p_low = p.lower()
        if p_low == low or p_low.startswith(low) or low in p_low.split():
            return p
    return None


def _chronotype(hour_counts: Counter[int]) -> str:
    if not hour_counts:
        return "Daytime Catalyst"
    bucket_scores = {
        label: sum(hour_counts[h] for h in hours)
        for label, hours in CHRONOTYPE_LABELS
    }
    return max(bucket_scores.items(), key=lambda kv: kv[1])[0]


def analyze_chat(parsed: ParsedChat) -> Dict[str, Any]:
    """Run full NLP & conversational analytics pipeline on a ParsedChat."""
    messages = parsed.messages
    participants = parsed.participants

    enriched_messages: List[Dict[str, Any]] = []
    clean_token_lists: List[List[str]] = []
    doc_texts: List[str] = []
    doc_indices: List[int] = []

    sender_tokens: Dict[str, Counter[str]] = defaultdict(Counter)
    global_tokens: Counter[str] = Counter()
    emoji_counter: Counter[str] = Counter()
    domain_counter: Counter[str] = Counter()
    emotion_counter: Counter[str] = Counter()
    sentiment_counter: Counter[str] = Counter()

    hourly_counts: Counter[int] = Counter()
    weekday_counts: Counter[int] = Counter()
    heatmap = [[0 for _ in range(24)] for _ in range(7)]  # 0=Mon..6=Sun

    daily_stats: Dict[str, Dict[str, Any]] = {}
    member_stats: Dict[str, Dict[str, Any]] = {
        p: {
            "name": p,
            "messages": 0,
            "words": 0,
            "chars": 0,
            "media": 0,
            "deleted": 0,
            "links": 0,
            "questions": 0,
            "emojis": 0,
            "sentiment_sum": 0.0,
            "scored_msgs": 0,
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "starters": 0,
            "closers": 0,
            "response_times_min": [],
            "hour_counts": Counter(),
            "emotions": Counter(),
            "top_emojis": Counter(),
        }
        for p in participants
    }

    # Conversational dynamics tracking
    edge_weights: Counter[Tuple[str, str]] = Counter()
    total_sessions = 1
    if messages:
        member_stats[messages[0].sender]["starters"] += 1

    prev_msg: Optional[ParsedMessage] = None

    for msg in messages:
        polarity, sent_label = _score_sentiment(msg.text, msg.emojis, msg.is_media, msg.is_deleted)
        emotion = _detect_emotion(msg.text, msg.emojis, msg.is_question, msg.is_media, msg.is_deleted)

        sentiment_counter[sent_label] += 1
        emotion_counter[emotion] += 1

        tokens = [] if (msg.is_media or msg.is_deleted) else _tokenize_for_nlp(msg.text)
        if tokens:
            clean_token_lists.append(tokens)
            doc_texts.append(" ".join(tokens))
            doc_indices.append(msg.index)
            sender_tokens[msg.sender].update(tokens)
            global_tokens.update(tokens)

        for em in msg.emojis:
            emoji_counter[em] += 1
        for url in msg.urls:
            dom = urlparse(url).netloc.lower().lstrip("www.")
            if dom:
                domain_counter[dom] += 1

        hr = msg.timestamp.hour
        wd = msg.timestamp.weekday()
        hourly_counts[hr] += 1
        weekday_counts[wd] += 1
        heatmap[wd][hr] += 1

        day_key = msg.timestamp.strftime("%Y-%m-%d")
        if day_key not in daily_stats:
            daily_stats[day_key] = {
                "date": day_key,
                "messages": 0,
                "words": 0,
                "sentiment_sum": 0.0,
                "scored": 0,
            }
        daily_stats[day_key]["messages"] += 1
        daily_stats[day_key]["words"] += msg.word_count
        if not msg.is_media and not msg.is_deleted:
            daily_stats[day_key]["sentiment_sum"] += polarity
            daily_stats[day_key]["scored"] += 1

        ms = member_stats[msg.sender]
        ms["messages"] += 1
        ms["words"] += msg.word_count
        ms["chars"] += msg.char_count
        ms["media"] += int(msg.is_media)
        ms["deleted"] += int(msg.is_deleted)
        ms["links"] += len(msg.urls)
        ms["questions"] += int(msg.is_question)
        ms["emojis"] += len(msg.emojis)
        ms["hour_counts"][hr] += 1
        ms["emotions"][emotion] += 1
        ms["top_emojis"].update(msg.emojis)
        if not msg.is_media and not msg.is_deleted:
            ms["sentiment_sum"] += polarity
            ms["scored_msgs"] += 1
        if sent_label == "Positive":
            ms["positive"] += 1
        elif sent_label == "Negative":
            ms["negative"] += 1
        else:
            ms["neutral"] += 1

        # Interaction graph + conversation turns
        if prev_msg is not None:
            gap_min = (msg.timestamp - prev_msg.timestamp).total_seconds() / 60.0
            if gap_min >= 120.0:
                total_sessions += 1
                member_stats[prev_msg.sender]["closers"] += 1
                ms["starters"] += 1
            elif msg.sender != prev_msg.sender and gap_min >= 0:
                edge_weights[(msg.sender, prev_msg.sender)] += 1.0
                ms["response_times_min"].append(gap_min)

        for mention in msg.mentions:
            target = _match_mention(mention, participants)
            if target and target != msg.sender:
                edge_weights[(msg.sender, target)] += 1.5

        enriched_messages.append(
            {
                "index": msg.index,
                "timestamp": msg.timestamp.isoformat(),
                "date": day_key,
                "time": msg.timestamp.strftime("%H:%M"),
                "sender": msg.sender,
                "text": msg.text,
                "is_media": msg.is_media,
                "is_deleted": msg.is_deleted,
                "is_edited": msg.is_edited,
                "is_question": msg.is_question,
                "urls": msg.urls,
                "mentions": msg.mentions,
                "emojis": msg.emojis,
                "word_count": msg.word_count,
                "sentiment": polarity,
                "sentiment_label": sent_label,
                "emotion": emotion,
                "topic_id": None,
            }
        )
        prev_msg = msg

    if messages:
        member_stats[messages[-1].sender]["closers"] += 1

    # Topic Modeling
    topics, msg_topic_map = _fit_topics(messages, doc_texts, doc_indices)
    topic_title_by_id = {t["id"]: t["title"] for t in topics}
    for emsg in enriched_messages:
        tid = msg_topic_map.get(emsg["index"])
        emsg["topic_id"] = tid
        emsg["topic_title"] = topic_title_by_id.get(tid) if tid is not None else None

    # Keywords, N-grams & Signature words
    wordcloud, bigrams, trigrams = _compute_ngrams_and_wordcloud(clean_token_lists, doc_texts)
    signature_words = _compute_signature_words(sender_tokens, global_tokens)

    # Finalize member summaries & badges
    total_msgs = len(messages)
    members_list: List[Dict[str, Any]] = []
    for name, ms in member_stats.items():
        avg_sent = round(ms["sentiment_sum"] / max(1, ms["scored_msgs"]), 3)
        avg_words = round(ms["words"] / max(1, ms["messages"] - ms["media"] - ms["deleted"]), 1)
        median_resp = (
            round(float(np.median(ms["response_times_min"])), 1)
            if ms["response_times_min"]
            else None
        )
        top_em = [e for e, _ in ms["top_emojis"].most_common(4)]
        chrono = _chronotype(ms["hour_counts"])
        dom_emotion = ms["emotions"].most_common(1)[0][0] if ms["emotions"] else "Neutral"

        members_list.append(
            {
                "name": name,
                "messages": ms["messages"],
                "share_pct": round(100.0 * ms["messages"] / max(1, total_msgs), 1),
                "words": ms["words"],
                "avg_words": avg_words,
                "media": ms["media"],
                "deleted": ms["deleted"],
                "links": ms["links"],
                "questions": ms["questions"],
                "emojis": ms["emojis"],
                "top_emojis": top_em,
                "avg_sentiment": avg_sent,
                "positive": ms["positive"],
                "neutral": ms["neutral"],
                "negative": ms["negative"],
                "starters": ms["starters"],
                "closers": ms["closers"],
                "median_response_min": median_resp,
                "chronotype": chrono,
                "dominant_emotion": dom_emotion,
                "signature_words": signature_words.get(name, []),
                "badges": [],
            }
        )

    members_list.sort(key=lambda m: -m["messages"])
    _assign_badges(members_list)

    # Timeline sorted chronologically
    timeline = []
    for day_key in sorted(daily_stats):
        ds = daily_stats[day_key]
        timeline.append(
            {
                "date": day_key,
                "messages": ds["messages"],
                "words": ds["words"],
                "avg_sentiment": round(ds["sentiment_sum"] / max(1, ds["scored"]), 3),
            }
        )

    # Top positive & negative message highlights
    substantive = [m for m in enriched_messages if not m["is_media"] and not m["is_deleted"] and m["word_count"] >= 3]
    top_positive = sorted([m for m in substantive if m["sentiment"] > 0.15], key=lambda m: -m["sentiment"])[:5]
    top_negative = sorted([m for m in substantive if m["sentiment"] < -0.15], key=lambda m: m["sentiment"])[:5]

    # Network graph data
    nodes = [
        {
            "id": m["name"],
            "messages": m["messages"],
            "share_pct": m["share_pct"],
            "avg_sentiment": m["avg_sentiment"],
        }
        for m in members_list[:16]
    ]
    node_ids = {n["id"] for n in nodes}
    edges = [
        {"source": src, "target": dst, "weight": round(w, 1)}
        for (src, dst), w in edge_weights.most_common(60)
        if src in node_ids and dst in node_ids
    ]

    # Overview KPIs
    avg_sentiment_all = round(
        sum(m["sentiment"] for m in enriched_messages if not m["is_media"] and not m["is_deleted"])
        / max(1, sum(1 for m in enriched_messages if not m["is_media"] and not m["is_deleted"])),
        3,
    )
    total_words = sum(m.word_count for m in messages)
    total_media = sum(int(m.is_media) for m in messages)
    total_deleted = sum(int(m.is_deleted) for m in messages)
    total_links = sum(len(m.urls) for m in messages)
    total_questions = sum(int(m.is_question) for m in messages)
    total_emojis = sum(len(m.emojis) for m in messages)
    peak_hour = hourly_counts.most_common(1)[0][0] if hourly_counts else 12
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    peak_weekday = weekday_names[weekday_counts.most_common(1)[0][0]] if weekday_counts else "Mon"
    peak_day = max(timeline, key=lambda d: d["messages"]) if timeline else None

    start_dt = messages[0].timestamp
    end_dt = messages[-1].timestamp
    span_days = max(1, (end_dt.date() - start_dt.date()).days + 1)

    overview = {
        "total_messages": total_msgs,
        "system_events": len(parsed.system_messages),
        "active_members": len(participants),
        "total_words": total_words,
        "avg_words_per_message": round(total_words / max(1, total_msgs - total_media - total_deleted), 1),
        "avg_sentiment": avg_sentiment_all,
        "sentiment_label": "Positive" if avg_sentiment_all >= 0.12 else ("Negative" if avg_sentiment_all <= -0.12 else "Balanced"),
        "total_media": total_media,
        "total_deleted": total_deleted,
        "total_links": total_links,
        "total_questions": total_questions,
        "total_emojis": total_emojis,
        "total_sessions": total_sessions,
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "span_days": span_days,
        "messages_per_day": round(total_msgs / span_days, 1),
        "peak_hour": peak_hour,
        "peak_weekday": peak_weekday,
        "peak_day": peak_day,
        "format_detected": parsed.format_detected,
        "date_order": parsed.date_order,
    }

    insights = _build_executive_insights(overview, members_list, topics, emotion_counter)

    return {
        "overview": overview,
        "insights": insights,
        "timeline": timeline,
        "hourly": [{"hour": h, "count": hourly_counts[h]} for h in range(24)],
        "weekday": [{"day": weekday_names[i], "count": weekday_counts[i]} for i in range(7)],
        "heatmap": heatmap,
        "composition": {
            "text": max(0, total_msgs - total_media - total_deleted - total_links - total_questions),
            "questions": total_questions,
            "links": total_links,
            "media": total_media,
            "deleted": total_deleted,
        },
        "sentiment_breakdown": {
            "Positive": sentiment_counter["Positive"],
            "Neutral": sentiment_counter["Neutral"],
            "Negative": sentiment_counter["Negative"],
        },
        "emotions": [
            {"emotion": k, "count": emotion_counter[k]}
            for k in ("Joy", "Excitement", "Gratitude", "Curiosity", "Frustration", "Sadness")
        ],
        "topics": topics,
        "wordcloud": wordcloud,
        "bigrams": bigrams,
        "trigrams": trigrams,
        "top_emojis": [{"emoji": e, "count": c} for e, c in emoji_counter.most_common(18)],
        "top_domains": [{"domain": d, "count": c} for d, c in domain_counter.most_common(12)],
        "members": members_list,
        "network": {"nodes": nodes, "edges": edges},
        "highlights": {
            "most_positive": top_positive,
            "most_negative": top_negative,
        },
        "messages": enriched_messages,
    }


def _assign_badges(members: List[Dict[str, Any]]) -> None:
    """Award meaningful NLP & conversational personality badges to members."""
    if not members:
        return
    most_active = max(members, key=lambda m: m["messages"])
    most_active["badges"].append("Top Contributor")

    by_sent = [m for m in members if m["messages"] >= 2]
    if by_sent:
        sunshine = max(by_sent, key=lambda m: m["avg_sentiment"])
        if sunshine["avg_sentiment"] > 0.15:
            sunshine["badges"].append("Positivity Catalyst")

        storyteller = max(by_sent, key=lambda m: m["avg_words"])
        if storyteller["avg_words"] >= 8:
            storyteller["badges"].append("Deep Storyteller")

        curious = max(by_sent, key=lambda m: m["questions"])
        if curious["questions"] >= 2:
            curious["badges"].append("Curious Mind")

        starter = max(by_sent, key=lambda m: m["starters"])
        if starter["starters"] >= 2:
            starter["badges"].append("Conversation Starter")

        emoji_star = max(by_sent, key=lambda m: m["emojis"])
        if emoji_star["emojis"] >= 3:
            emoji_star["badges"].append("Emoji Maestro")

        fast_list = [m for m in by_sent if m["median_response_min"] is not None]
        if fast_list:
            fastest = min(fast_list, key=lambda m: m["median_response_min"])
            fastest["badges"].append("Quick Responder")

    for m in members:
        if m["chronotype"] == "Night Owl" and "Night Owl" not in m["badges"]:
            m["badges"].append("Night Owl")


def _build_executive_insights(
    overview: Dict[str, Any],
    members: List[Dict[str, Any]],
    topics: List[Dict[str, Any]],
    emotion_counter: Counter[str],
) -> List[str]:
    insights: List[str] = []
    if not members:
        return insights

    top = members[0]
    insights.append(
        f"{top['name']} leads the conversation with {top['messages']} messages ({top['share_pct']}% of chat volume) "
        f"and a {top['chronotype'].lower()} activity pattern."
    )

    peak_hr = overview["peak_hour"]
    hr_str = datetime(2026, 1, 1, peak_hr).strftime("%-I %p")
    insights.append(
        f"Group activity peaks on {overview['peak_weekday']}s around {hr_str}, averaging "
        f"{overview['messages_per_day']} messages/day across {overview['total_sessions']} conversation sessions."
    )

    pos_members = [m for m in members if m["messages"] >= 2]
    if pos_members:
        brightest = max(pos_members, key=lambda m: m["avg_sentiment"])
        top_emo = max(
            ((k, emotion_counter[k]) for k in ("Joy", "Excitement", "Gratitude", "Curiosity", "Frustration", "Sadness")),
            key=lambda kv: kv[1],
        )
        insights.append(
            f"Overall group tone is {overview['sentiment_label']} (polarity {overview['avg_sentiment']:+.2f}), "
            f"led by {top_emo[0]} ({top_emo[1]} messages). {brightest['name']} brings the highest positivity ({brightest['avg_sentiment']:+.2f})."
        )

    if topics:
        top_topic_titles = ", ".join(t["title"] for t in topics[:2])
        insights.append(
            f"Scikit-Learn NMF topic modeling uncovered {len(topics)} primary themes, dominated by: {top_topic_titles}."
        )

    return insights


def search_messages(
    analysis: Dict[str, Any],
    query: str = "",
    sender: str = "",
    sentiment_label: str = "",
    emotion: str = "",
    topic_id: Optional[int] = None,
    only_questions: bool = False,
    only_links: bool = False,
    limit: int = 120,
) -> List[Dict[str, Any]]:
    """Filter and semantically rank messages using TF-IDF cosine similarity + exact match boost."""
    msgs: List[Dict[str, Any]] = analysis.get("messages", [])
    filtered = []
    for m in msgs:
        if sender and m["sender"] != sender:
            continue
        if sentiment_label and m["sentiment_label"] != sentiment_label:
            continue
        if emotion and m["emotion"] != emotion:
            continue
        if topic_id is not None and m.get("topic_id") != topic_id:
            continue
        if only_questions and not m["is_question"]:
            continue
        if only_links and not m["urls"]:
            continue
        filtered.append(m)

    clean_q = query.strip()
    if not clean_q:
        return [{**m, "relevance": None} for m in filtered[:limit]]

    if not filtered:
        return []

    q_lower = clean_q.lower()
    corpus = [f"{m['sender']} {m['text']}" for m in filtered]
    scored_results: List[Tuple[float, Dict[str, Any]]] = []

    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=TFIDF_STOPWORDS)
        mat = vec.fit_transform(corpus)
        q_vec = vec.transform([clean_q])
        sims = cosine_similarity(q_vec, mat).ravel()
    except ValueError:
        sims = np.zeros(len(filtered))

    for idx, m in enumerate(filtered):
        exact_boost = 0.55 if q_lower in m["text"].lower() or q_lower in m["sender"].lower() else 0.0
        score = float(sims[idx]) + exact_boost
        if score > 0.01:
            scored_results.append((score, {**m, "relevance": round(min(1.0, score), 3)}))

    scored_results.sort(key=lambda item: (-item[0], item[1]["index"]))
    return [item[1] for item in scored_results[:limit]]


def render_html_report(analysis: Dict[str, Any], chat_title: str = "WhatsApp Group Chat") -> str:
    """Render a clean, standalone HTML summary report of the NLP analysis."""
    ov = analysis["overview"]
    insights_li = "".join(f"<li>{html.escape(i)}</li>" for i in analysis["insights"])
    topics_rows = "".join(
        f"<tr><td><strong>{html.escape(t['title'])}</strong></td>"
        f"<td>{t['message_count']} ({t['share_pct']}%)</td>"
        f"<td>{html.escape(', '.join(k['term'] for k in t['keywords']))}</td></tr>"
        for t in analysis["topics"]
    )
    member_rows = "".join(
        f"<tr><td>{html.escape(m['name'])}</td><td>{m['messages']}</td><td>{m['share_pct']}%</td>"
        f"<td>{m['words']}</td><td>{m['avg_sentiment']:+.2f}</td><td>{html.escape(m['chronotype'])}</td>"
        f"<td>{html.escape(', '.join(m['signature_words'][:4]))}</td></tr>"
        for m in analysis["members"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>NLP Report — {html.escape(chat_title)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 980px; margin: 2rem auto; padding: 0 1.5rem; color: #111827; line-height: 1.55; }}
    h1 {{ color: #065f46; margin-bottom: 0.25rem; }}
    .meta {{ color: #4b5563; margin-bottom: 1.5rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 1rem; margin: 1.5rem 0; }}
    .card {{ background: #f3f4f6; border-radius: 10px; padding: 1rem; }}
    .card .val {{ font-size: 1.5rem; font-weight: 700; color: #047857; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1rem 0 2rem; }}
    th, td {{ text-align: left; padding: 0.6rem 0.75rem; border-bottom: 1px solid #e5e7eb; }}
    th {{ background: #f9fafb; font-weight: 600; }}
  </style>
</head>
<body>
  <h1>ChatPulse NLP Report: {html.escape(chat_title)}</h1>
  <p class="meta">Period: {ov['start_date']} to {ov['end_date']} ({ov['span_days']} days) • Format: {ov['format_detected'].upper()}</p>
  <div class="grid">
    <div class="card"><div>Total Messages</div><div class="val">{ov['total_messages']}</div></div>
    <div class="card"><div>Active Members</div><div class="val">{ov['active_members']}</div></div>
    <div class="card"><div>Total Words</div><div class="val">{ov['total_words']:,}</div></div>
    <div class="card"><div>Avg Sentiment</div><div class="val">{ov['avg_sentiment']:+.2f} ({ov['sentiment_label']})</div></div>
    <div class="card"><div>Questions Asked</div><div class="val">{ov['total_questions']}</div></div>
    <div class="card"><div>Links Shared</div><div class="val">{ov['total_links']}</div></div>
  </div>
  <h2>Executive NLP Insights</h2>
  <ul>{insights_li}</ul>
  <h2>Discovered Topics (TF-IDF + NMF)</h2>
  <table><thead><tr><th>Topic</th><th>Messages</th><th>Top Keywords</th></tr></thead><tbody>{topics_rows}</tbody></table>
  <h2>Participant Analytics</h2>
  <table><thead><tr><th>Member</th><th>Messages</th><th>Share</th><th>Words</th><th>Avg Sentiment</th><th>Chronotype</th><th>Signature Words</th></tr></thead><tbody>{member_rows}</tbody></table>
</body>
</html>"""
