import torch
from torch import nn
import torch.optim as optim

import re

import pandas as pd

df = pd.read_csv("C:\\Users\\willb\\Code Bits and Bobs\\neural network test\\IMDB Dataset.csv", nrows=1000)  # change path and nrows as needed


new_words = set()


embedding_dim = 30

def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())

def encode_sentence(text):
    tokens = tokenize(text)
    return [
        word_to_index.get(token, word_to_index["<UNK>"])
        for token in tokens
    ]

# read vocab file

with open("C:\\Users\\willb\\Code Bits and Bobs\\neural network test\\common_words.txt", "r", encoding="utf-8") as f:
    words = [line.strip().lower() for line in f]

# add special tokens
words = ["<PAD>", "<UNK>"] + words

# remove duplicates (just in case)
words = list(dict.fromkeys(words))

# create mappings
word_to_index = {word: i for i, word in enumerate(words)}
index_to_word = {i: word for word, i in word_to_index.items()}


for text in df["review"]:   # change column name if needed
    tokens = tokenize(text)
    for word in tokens:
        if word not in word_to_index:
            new_words.add(word)

#print(len(word_to_index), "words in vocab before adding new words")

for word in new_words:
    word_to_index[word] = len(word_to_index)

#print(len(new_words), "new words found in dataset")

#print(len(word_to_index), "unique words in vocab")

#print(encode_sentence("I am very happy today"))
#print(encode_sentence("This country is amazing"))


class AttentionModel:
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        
        # embeddings
        self.E = torch.randn(vocab_size, embedding_dim, requires_grad=True)

        # attention parameters
        self.Wa = torch.randn(hidden_dim, embedding_dim, requires_grad=True)
        self.ba = torch.zeros(hidden_dim, requires_grad=True)
        self.w = torch.randn(hidden_dim, requires_grad=True)

        # classifier
        self.Wc = torch.randn(num_classes, embedding_dim, requires_grad=True)
        self.bc = torch.zeros(num_classes, requires_grad=True)

    def forward(self, x_indices):
    # x_indices: (B, L)

        X = self.E[x_indices]              # (B, L, d)

        # attention scores
        H = torch.tanh(X @ self.Wa.T + self.ba)   # (B, L, hidden)
        e = H @ self.w                            # (B, L)

        alpha = torch.softmax(e, dim=1)           # (B, L)

        # weighted sum
        h = torch.sum(alpha.unsqueeze(2) * X, dim=1)   # (B, d)

        # classifier
        z = self.Wc @ h.T + self.bc.unsqueeze(1)       # (num_classes, B)
        t = torch.softmax(z.T, dim=1)                  # (B, num_classes)

        return t
        