import re
from functools import lru_cache

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from pymorphy3 import MorphAnalyzer


STOPWORDS = frozenset("""
без был была были быть в вам вас весь во вот все всего вы где да даже для до
его ее если есть еще же за здесь и из или им их к как ко когда кого кто ли
либо между мы на над надо наш не него нее нет ни но ну о об один она они оно
от по под при про раз с сам себя со так также там те тем то того тоже только
том тот тут ты у уж уже хотя чем через что чтобы эта эти это я который такой
свой мочь иметь данный иной весь каждый любой самый
""".split())


def prepare_topic_corpus(texts):
    morph = MorphAnalyzer()

    @lru_cache(maxsize=None)
    def lemmatize(token):
        return morph.parse(token)[0].normal_form

    tokens = []
    for text in texts:
        words = re.findall(r"\b[а-яё]{3,}\b", text.lower())
        lemmas = (lemmatize(word) for word in words if word not in STOPWORDS)
        tokens.append([lemma for lemma in lemmas if lemma not in STOPWORDS])

    dictionary = Dictionary(tokens)
    dictionary.filter_extremes(no_below=3, no_above=0.6)
    tokens = [[word for word in document if word in dictionary.token2id] for document in tokens]
    bow_corpus = [dictionary.doc2bow(document) for document in tokens]
    return tokens, dictionary, bow_corpus


def compare_topic_counts(tokens, dictionary, bow_corpus, topic_counts):
    models = {}
    coherence = {}
    for count in topic_counts:
        model = LdaModel(
            corpus=bow_corpus,
            id2word=dictionary,
            num_topics=count,
            random_state=42,
            passes=20,
            iterations=100,
        )
        models[count] = model
        coherence[count] = CoherenceModel(
            model=model, texts=tokens, dictionary=dictionary,
            coherence="c_v", topn=10, processes=1,
        ).get_coherence()
    return models, coherence
