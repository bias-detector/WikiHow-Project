def mean_dependency_length(dependency_lengths):
    if len(dependency_lengths) == 0:
        return 0
    return sum(dependency_lengths) / len(dependency_lengths)


def dependency_length(doc):
    dependency_lengths = []
    for token in doc:
        if token.dep_ != "ROOT":
            dependency_lengths.append(token.i - token.head.i)
    return dependency_lengths


def dependency_length_without_punctuation(doc):
    dependency_lengths = []
    for token in doc:
        if token.dep_ != "ROOT" and token.pos_ != "PUNCT":
            dependency_lengths.append(token.i - token.head.i)
    return dependency_lengths


    