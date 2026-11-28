import pytest

from atlas_rag.tokenizer import (
    END_OF_WORD,
    BPETokenizer,
    content_words,
    pre_tokenize,
    train_bpe,
)

CORPUS = [
    "retrieval systems retrieve relevant documents for a query",
    "retrieval augmented generation grounds answers in evidence",
    "the tokenizer merges frequent pairs into subword tokens",
    "tokens and tokenization matter for language models",
]


def test_pre_tokenize_lowercases_and_splits_punctuation():
    assert pre_tokenize("Hello, world!") == ["hello", ",", "world", "!"]


def test_content_words_removes_stopwords():
    assert content_words("What is the capital of France?") == ["capital", "france"]


def test_train_bpe_is_deterministic():
    first = train_bpe(CORPUS, num_merges=24)
    second = train_bpe(CORPUS, num_merges=24)
    assert first.merges == second.merges
    assert first.vocab == second.vocab


def test_training_adds_merge_tokens_to_vocab():
    tokenizer = train_bpe(CORPUS, num_merges=16)
    assert len(tokenizer.merges) <= 16
    for left, right in tokenizer.merges:
        assert left + right in tokenizer.vocab
    assert END_OF_WORD in tokenizer.vocab


def test_encode_decode_roundtrip():
    tokenizer = train_bpe(CORPUS, num_merges=32)
    for text in CORPUS + ["unseen wobble tokens"]:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_bpe_learns_whole_words_from_the_corpus():
    tokenizer = train_bpe(CORPUS, num_merges=64)
    assert tokenizer.encode("retrieval") == ["retrieval" + END_OF_WORD]
    assert any(len(token) > 3 for token in tokenizer.encode("retrieval retrieval"))


def test_zero_merges_is_a_character_tokenizer():
    tokenizer = train_bpe(CORPUS, num_merges=0)
    assert tokenizer.merges == ()
    assert tokenizer.encode("ab") == ["a", "b", END_OF_WORD]


def test_save_and_load(tmp_path):
    tokenizer = train_bpe(CORPUS, num_merges=20)
    path = tmp_path / "bpe.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.merges == tokenizer.merges
    assert loaded.vocab == tokenizer.vocab
    assert loaded.encode("retrieval augmented") == tokenizer.encode("retrieval augmented")


def test_invalid_training_arguments():
    with pytest.raises(ValueError):
        train_bpe(CORPUS, num_merges=-1)
    with pytest.raises(ValueError):
        train_bpe(CORPUS, min_frequency=0)
