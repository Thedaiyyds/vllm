import sys
from vllm import SamplingParams
from vllm.tokenizers import get_tokenizer
from http_interleaved import word_lists

tok = get_tokenizer(sys.argv[1])
for k,phrases in word_lists().items():
    sp = SamplingParams(bad_words=phrases)
    sp.update_from_tokenizer(tok)
    words = sp.bad_words_token_ids
    print(k, len(phrases), len(words), sum(map(len, words)), min(map(len,words)), max(map(len,words)))
