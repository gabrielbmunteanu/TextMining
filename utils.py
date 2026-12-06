import re
from unidecode import unidecode
import nltk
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
                    tokenized_output = False, no_stopwords = False, 
                    lemmatized = False, stemmed = False
                    ,list_pos = ["n","v","a","r","s"], pos_tags_list = "no_pos"
                    ,print_output = False,**kwargs):
    
    if ascii_fold:
        text = unidecode(raw_text)
    for pat, rep in CENSOR:
        text = pat.sub(rep, text)

    clean_text = regex_clean(text, **kwargs)

    tokenized_text = nltk.tokenize.word_tokenize(clean_text)

    # Expand the contractions the tokenizer split off. With no_punctuation=True most
    # apostrophes are already gone ("don't" arrives as "dont"), so mostly "I'm" gets here.
    tokenized_text = [re.sub("'m","am",token) for token in tokenized_text]
    tokenized_text = [re.sub("n't","not",token) for token in tokenized_text]
    tokenized_text = [re.sub("'s","is",token) for token in tokenized_text]


    if lemmatized == True:
        tokenized_text = [lemmatize_all(token, list_pos=list_pos) for token in tokenized_text]

    # Porter stemming cuts suffixes by rule, so a stem need not be a real word.
    if stemmed == True:
        porterstemmer = nltk.stem.PorterStemmer()
        tokenized_text = [porterstemmer.stem(token) for token in tokenized_text]

    # NLTK's English stopword list, compared in lowercase so "The" goes as well as "the".
    if no_stopwords == True:
        stopwords = nltk.corpus.stopwords.words("english")
        tokenized_text = [item for item in tokenized_text if item.lower() not in stopwords]

     # Tagging runs before lowercasing, so capital letters still reach the tagger.
    # "pos_dictionary" is accepted here, but no branch below returns a dictionary.
    if pos_tags_list == "pos_list" or pos_tags_list == "pos_tuples" or pos_tags_list == "pos_dictionary":
        pos_tuples = nltk.tag.pos_tag(tokenized_text)
        pos_tags = [pos[1] for pos in pos_tuples]

    if lowercase == True:
        tokenized_text = [item.lower() for item in tokenized_text]

    # Show the input and its tokens, for checking one text at a time.
    if print_output == True:
        print(raw_text)
        print(tokenized_text)

    if pos_tags_list == "pos_list":
        return (tokenized_text, pos_tags)
    elif pos_tags_list == "pos_tuples":
        return pos_tuples

    else:
        if tokenized_output == True:
            return tokenized_text
        else:
            # Join the tokens back into one string, the input the sklearn vectorisers expect.
            detokenizer = TreebankWordDetokenizer()
            detokens = detokenizer.detokenize(tokenized_text)
            return str(detokens)

