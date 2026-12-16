import torch
from main import *
from training import labels


model = AttentionModel(
    vocab_size=len(word_to_index),
    embedding_dim=embedding_dim,
    hidden_dim=8,
    num_classes=len(labels)
)

weights = torch.load("model_weights.pth")

model.E = weights["E"].requires_grad_(True)
model.Wa = weights["Wa"].requires_grad_(True)
model.ba = weights["ba"].requires_grad_(True)
model.w = weights["w"].requires_grad_(True)
model.Wc = weights["Wc"].requires_grad_(True)
model.bc = weights["bc"].requires_grad_(True)

def predict(sentence):
    x = torch.tensor(encode_sentence(sentence))
    t = model.forward(x)
    pred = torch.argmax(t).item()
    print(sentence, "->", labels[pred])

predict("i loved the acting, great film")

