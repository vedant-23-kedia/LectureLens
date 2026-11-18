

# --------------------------------------------------- the phantom bigrams

def test_a_phrase_the_stopword_step_invented_is_dropped():
    """KeyBERT's vectoriser removes stopwords before forming n-grams, so
    "refracting surfaces and mu is the relative refractive index" yields the
    bigram `surfaces mu`. It was never said and means nothing; one physics
    lecture published it as a key term."""
    from lecturelens.nlp.keywords import real_phrases

    text = ("those refracting surfaces and mu is the relative refractive "
            "index, and in case of mirrors the principal axis matters")
    kept = [phrase for phrase, _ in real_phrases(
        [("surfaces mu", 0.5), ("case mirrors", 0.5),
         ("relative refractive", 0.5), ("principal axis", 0.5)], text)]

    assert kept == ["relative refractive", "principal axis"]


def test_a_single_word_is_never_a_phantom():
    """It cannot be straddling anything."""
    from lecturelens.nlp.keywords import is_contiguous_phrase

    assert is_contiguous_phrase("magnification", "nothing relevant here")


def test_a_hyphenated_phrase_still_matches():
    from lecturelens.nlp.keywords import is_contiguous_phrase

    assert is_contiguous_phrase("ray diagram", "a ray-diagram for the lens")


def test_matching_ignores_case():
    from lecturelens.nlp.keywords import is_contiguous_phrase

    assert is_contiguous_phrase("snell law", "Snell Law of refraction")


def test_a_phrase_must_match_whole_words():
    """`cave lens` must not match inside "concave lenses"."""
    from lecturelens.nlp.keywords import is_contiguous_phrase

    assert not is_contiguous_phrase("cave lens", "a concave lenses diagram")
