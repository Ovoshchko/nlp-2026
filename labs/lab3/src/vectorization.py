from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def _vectorize(vectorizer, train_texts, test_texts):
    train_vectors = vectorizer.fit_transform(train_texts)
    test_vectors = vectorizer.transform(test_texts)
    return vectorizer, train_vectors, test_vectors


def vectorize_bow(train_texts, test_texts):
    """Return the fitted BoW vectorizer and the train and test matrices."""
    return _vectorize(CountVectorizer(), train_texts, test_texts)


def vectorize_tfidf(train_texts, test_texts):
    """Return the fitted TF-IDF vectorizer and the train and test matrices."""
    return _vectorize(TfidfVectorizer(), train_texts, test_texts)
