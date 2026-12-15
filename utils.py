import re
import html
import unicodedata
import pandas as pd
from unidecode import unidecode
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize.treebank import TreebankWordDetokenizer



SECTIONS = r"(pre[- ]?chorus|post[- ]?chorus|chorus|verse|hook|bridge|intro|outro|refrain|interlude|breakdown|instrumental|skit)"
TAG_DICT = {"pre-chorus": "chorus", "prechorus": "chorus", "pre chorus": "chorus",
         "post-chorus": "chorus", "postchorus": "chorus", "post chorus": "chorus",
         "chorus": "chorus", "refrain": "chorus", "hook": "hook", "verse": "verse",
         "bridge": "bridge", "intro": "intro", "outro": "outro",
         "interlude": "interlude", "breakdown": "breakdown",
         "instrumental": "instrumental", "skit": "skit"}

def normalize_tags(m):
    return f"[{TAG_DICT[m.group(1).lower()]}]"

# --- tags ---
TAG_RE      = re.compile(rf"[\[\(]\s*{SECTIONS}\b[^\]\)\n]*[\]\)]", re.I)
ALT_TAG_RE  = re.compile(rf"^[ \t]*{SECTIONS}\b[^\n:]{{0,30}}:", re.I | re.M)   # "Verse 1:" lines
LEFTOVER_RE = re.compile(r"\[(?!(?:verse|chorus|hook|bridge|intro|outro|interlude|breakdown|instrumental|skit)\])[^\]\n]*\]")
ANY_BRACKET_RE = re.compile(r"\[[^\]\n]*\]")

# --- boilerplate ---
LRC_RE      = re.compile(r"\[\d{2}:\d{2}(?:\.\d{2,3})?\]")
REPEAT_RE   = re.compile(r"[\[\(]\s*x\s*\d+\s*[\)\]]", re.I)
HEADER_RE   = re.compile(r"\A[^\n]*?(?:contributors?|lyrics)[ \t]*(?:\n|\Z)", re.I)  # first line only
ALSO_LIKE_RE= re.compile(r"you might also like", re.I)
EMBED_RE    = re.compile(r"\d*embed\s*\Z", re.I)

# --- censored words: (?<!\w) / (?!\w) work even when the word ends in '*' ---
CENSOR = [(re.compile(p, re.I), r) for p, r in [
    (r"(?<!\w)b\w*\*+\w*(?!\w)", "bitch"), (r"(?<!\w)f\w*\*+\w*(?!\w)", "fuck"),
    (r"(?<!\w)s\w*\*+\w*(?!\w)", "shit"),  (r"(?<!\w)a\w*\*+\w*(?!\w)", "ass"),
    (r"(?<!\w)n\w*\*+\w*(?!\w)", "nigga"), (r"(?<!\w)p\w*\*+\w*(?!\w)", "pussy")]]

PUNCT_RE = re.compile(r"[\u0021-\u0026\u0028-\u002F\u003A-\u003F\u005B-\u005F\u2010-\u2028\ufeff]+")  # keeps '

def regex_clean(text,tags="normalize",
                keep_newlines=True,
                keep_punct=True):
    
    text = LRC_RE.sub("", text)
    text = REPEAT_RE.sub("", text)
    text = HEADER_RE.sub("", text)
    text = ALSO_LIKE_RE.sub("", text)
    text = EMBED_RE.sub("", text)

    """tags: 'normalize' | 'remove' | 'keep'"""

    if tags == "normalize":
            text = TAG_RE.sub(normalize_tags, text)
            text = ALT_TAG_RE.sub(normalize_tags, text)
            text = LEFTOVER_RE.sub("", text)
    elif tags == "remove":
        text = TAG_RE.sub("", text)
        text = ALT_TAG_RE.sub("", text)
        text = ANY_BRACKET_RE.sub("", text)

    if not keep_punct:                      # use with tags='remove' or the [ ] get stripped
        text = PUNCT_RE.sub(" ", text)      # space, not "", so words don't glue together

    if keep_newlines:
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
    else:
        text = re.sub(r"\s+", " ", text)

    return text

def lemmatize_all(token, list_pos=["n","v","a","r","s"]):
    """Lemmatise one token once for each WordNet part of speech in list_pos.

    WordNet needs a part of speech to lemmatise, so the token passes through the
    noun, verb, adjective, adverb and satellite-adjective lemmatisers in turn,
    each pass working on the output of the previous one.
    """

    wordnet_lem = nltk.stem.WordNetLemmatizer()
    for arg_1 in list_pos:
        token = wordnet_lem.lemmatize(token, arg_1)
    return token


def preprocess_text(raw_text, lowercase=False, ascii_fold=True, 
                    tokenized_output=False, no_stopwords=False, 
                    lemmatized=False, stemmed=False,
                    list_pos=["n", "v", "a", "r", "s"], pos_tags_list="no_pos",
                    print_output=False, for_transformer=False, **kwargs):
    
    text = str(raw_text)
    if ascii_fold:
        text = unidecode(text)
    for pat, rep in CENSOR:
        text = pat.sub(rep, text)

    clean_text = regex_clean(text, **kwargs)

    # Fast path for RoBERTa: preserves punctuation, casing, [tags], and newlines
    if for_transformer:
        return clean_text.lower() if lowercase else clean_text

    tokenized_text = nltk.tokenize.word_tokenize(clean_text)

    # Expand the contractions the tokenizer split off. With no_punctuation=True most
    # apostrophes are already gone ("don't" arrives as "dont"), so mostly "I'm" gets here.
    tokenized_text = [re.sub("'m","am",token) for token in tokenized_text]
    tokenized_text = [re.sub("n't","not",token) for token in tokenized_text]
    tokenized_text = [re.sub("'s","is",token) for token in tokenized_text]


    if lemmatized:
        tokenized_text = [lemmatize_all(token, list_pos=list_pos) for token in tokenized_text]

    if stemmed:
        porterstemmer = nltk.stem.PorterStemmer()
        tokenized_text = [porterstemmer.stem(token) for token in tokenized_text]

    if no_stopwords:
        stopwords = set(nltk.corpus.stopwords.words("english"))
        tokenized_text = [item for item in tokenized_text if item.lower() not in stopwords]

    if pos_tags_list in ("pos_list", "pos_tuples", "pos_dictionary"):
        pos_tuples = nltk.tag.pos_tag(tokenized_text)
        pos_tags = [pos[1] for pos in pos_tuples]

    if lowercase:
        tokenized_text = [item.lower() for item in tokenized_text]

    if print_output:
        print(raw_text)
        print(tokenized_text)

    if pos_tags_list == "pos_list":
        return (tokenized_text, pos_tags)
    elif pos_tags_list == "pos_tuples":
        return pos_tuples
    elif tokenized_output:
        return tokenized_text
    else:
        detokenizer = TreebankWordDetokenizer()
        return str(detokenizer.detokenize(tokenized_text))




################ New ############################################################################################################################




import html
import re
import unicodedata

import nltk
import pandas as pd
from nltk.stem import PorterStemmer, WordNetLemmatizer
from unidecode import unidecode


def setup_nltk():
    """Download the NLTK resources used below (safe to call more than once)."""
    for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet",
                "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
        nltk.download(pkg, quiet=True)


# =============================================================================
# 1. CLEANING
# =============================================================================

def clean_lyrics(lyrics, boilerplate=True, web=True, tags=True, unicode=True,
                 quotes=True, emojis=True, censor=True, ascii_fold=True, whitespace=True):
    """Clean a Series of lyrics. Returns (clean_series, report).
    report: one row per cleaning step -> songs changed and characters removed (negative = added)."""

    sections = r"(?:pre[- ]?chorus|post[- ]?chorus|chorus|verse|hook|bridge|intro|outro|refrain|interlude|breakdown|instrumental|skit)"

    def rx(pattern, repl=""):
        return lambda s: s.str.replace(pattern, repl, regex=True)

    steps = [("line endings", rx(r"\r\n?", "\n"))]  # always first

    if unicode:  # before the regexes, so full-width brackets etc. are already normal
        steps += [("unicode NFKC",     lambda s: s.map(lambda x: unicodedata.normalize("NFKC", x))),
                  ("zero-width / BOM", rx(r"[\u200b\ufeff]"))]
    if quotes:
        steps += [("curly quotes", lambda s: (s.str.replace("’", "'", regex=False).str.replace("‘", "'", regex=False)
                                               .str.replace("“", '"', regex=False).str.replace("”", '"', regex=False)))]
    if boilerplate:
        steps += [("timestamps",          rx(r"\[\d{2}:\d{2}(?:\.\d{2,3})?\]")),
                  ("repeat marks (x2)",   rx(r"(?i)[\[\(]\s*(?:x\s*\d+|\d+\s*x)\s*[\)\]]|(?<!\w)(?:x\d+|\d+x)(?!\w)")),
                  ("'Lyrics' header",     rx(r"(?i)\A[^\n]*?(?:contributors?|lyrics)[ \t]*(?:\n|\Z)")),
                  ("you might also like", rx(r"(?i)you might also like")),
                  ("'Hosted by' lines",   rx(r"(?im)^[ \t]*hosted by\b[^\n]*$")),   # new
                  ("trailing Embed",      rx(r"(?i)\d*embed\s*\Z"))]
    if web:
        steps += [("<br> -> newline", rx(r"(?i)<br\s*/?>", "\n")),
                  ("URLs",            rx(r"(?i)(?:https?://|www\.)\S+")),
                  ("emails",          rx(r"(?i)\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
                  ("HTML tags",       rx(r"(?i)</?(?:i|b|u|em|strong|p|div|span|a)\b[^>]*>")),
                  ("HTML entities",   lambda s: s.map(html.unescape))]
    if tags:
        steps += [("section tags",     rx(rf"(?i)\[\s*{sections}\b[^\]\n]*\]|\(\s*{sections}(?:\s*\d+)?\s*\)")),  # (...) only if it is just the tag
                  ("'Verse 1:' lines", rx(rf"(?im)^[ \t]*{sections}\b[^\n:]{{0,30}}:")),
                  ("other [brackets]", rx(r"\[[^\]\n]*\]")),
                  ("bare section words", rx(rf"(?im)^[ \t]*[\(\[]?\s*(?:repeat\s+)?{sections}(?:\s*\d+)?\s*(?:x\d+)?[\)\]]?[ \t]*$"))]
    if emojis:
        steps += [("emojis", rx(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]"))]
    if censor:  # keeps the "mother" prefix and common endings: f**king -> fucking, b*tches -> bitches
        steps += [(f"censored -> {r}",
                   rx(rf"(?i)(?<![\w*])(mother)?{c}\w{{0,2}}\*+\w*?(ing|in|ers|er|ed|es|s|z)?(?!\w)", rf"\1{r}\2"))
                  for c, r in [("b", "bitch"), ("f", "fuck"), ("s", "shit"),
                               ("a", "ass"), ("n", "nigga"), ("p", "pussy")]]
    if ascii_fold:
        steps += [("ASCII fold", lambda s: s.map(unidecode))]
    if whitespace:  # always last
        steps += [("whitespace", lambda s: (s.str.replace(r"[ \t]*\n[ \t]*", "\n", regex=True)
                                             .str.replace(r"[ \t]+", " ", regex=True)
                                             .str.replace(r"\n{3,}", "\n\n", regex=True)
                                             .str.strip()))]

    s = lyrics.fillna("")
    rows = []
    for name, fn in steps:
        new = fn(s)
        rows.append({"step": name,
                     "songs_changed": int((new != s).sum()),
                     "chars_removed": int(s.str.len().sum() - new.str.len().sum())})
        s = new
    return s, pd.DataFrame(rows).set_index("step")


# =============================================================================
# 2. PREPROCESSING (cleaned text -> tokens / string)
# =============================================================================

for pkg in ["wordnet", "stopwords"]:  # so the notebook runs on any machine
    nltk.download(pkg, quiet=True)

# Lyrics-aware contraction rules (order matters: irregular forms first)
CONTRACTIONS = [(re.compile(p, re.I), r) for p, r in [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bain't\b", "is not"),
    (r"\bshan't\b", "shall not"), (r"\blet's\b", "let us"),
    (r"n't\b", " not"), (r"'re\b", " are"), (r"'ve\b", " have"), (r"'ll\b", " will"),
    (r"'m\b", " am"), (r"'d\b", " would"),
    (r"\b(it|that|he|she|there|here|what|who|where|how)'s\b", r"\1 is"),
    (r"'s\b", ""),                       # possessive: John's -> John
    (r"(?<=\w\w)in'(?!\w)", "ing"),      # lovin' -> loving
]]

STOP = set(nltk.corpus.stopwords.words("english")) - {"no", "nor", "not"}  # keep negations for sentiment
LEMMA = WordNetLemmatizer()
STEM = PorterStemmer()
_LEMMAS = {}  # cache: (token, pos) -> lemma


def _lemma(token, wn_pos):
    key = (token, wn_pos)
    if key not in _LEMMAS:
        _LEMMAS[key] = LEMMA.lemmatize(token, wn_pos)
    return _LEMMAS[key]


def preprocess_lyrics(text, lowercase=True, contractions=True, remove_stopwords=False,
                      lemmatize=False, stem=False, tokenized_output=False):
    """Turns an already cleaned lyric (output of clean_lyrics) into normalised tokens or a string."""

    # Step 1 - lowercase
    text = str(text)
    if lowercase:
        text = text.lower()

    # Step 2 - expand contractions
    if contractions:
        for pat, rep in CONTRACTIONS:
            text = pat.sub(rep, text)

    # Step 3 - tokenise (words/numbers only; punctuation and newlines disappear here)
    tokens = re.findall(r"[A-Za-z0-9]+", text)

    # Step 4 - remove stopwords (before lemmatising/stemming, so "has" does not become "ha" first)
    if remove_stopwords:
        tokens = [t for t in tokens if t.lower() not in STOP]

    # Step 5 - lemmatise (verb first, then noun: was -> be, hearts -> heart)
    #          words ending in "ss"/"us" are skipped, otherwise boss -> bos, pass -> pas, us -> u
    if lemmatize:
        tokens = [t if t.endswith(("ss", "us")) else _lemma(_lemma(t, "v"), "n") for t in tokens]

    # Step 6 - stem
    if stem:
        tokens = [STEM.stem(t) for t in tokens]

    # Step 7 - output
    return tokens if tokenized_output else " ".join(tokens)


def _process_chunk(chunk, kwargs):
    return [preprocess_lyrics(t, **kwargs) for t in chunk]


def preprocess_series(texts, n_jobs=1, chunk_size=2000, **kwargs):
    """preprocess_lyrics over a Series. n_jobs=-1 uses all cores."""
    if n_jobs == 1:
        return pd.Series(_process_chunk(texts.tolist(), kwargs), index=texts.index)
    from joblib import Parallel, delayed
    vals = texts.tolist()
    chunks = [vals[i:i + chunk_size] for i in range(0, len(vals), chunk_size)]
    res = Parallel(n_jobs=n_jobs)(delayed(_process_chunk)(c, kwargs) for c in chunks)
    return pd.Series([x for r in res for x in r], index=texts.index)