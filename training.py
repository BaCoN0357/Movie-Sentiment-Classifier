from main import *
import torch


labels = ["negative", "positive"]
label_to_index = {
    "negative": 0,
    "positive": 1
}


dataset = []

def create_batches(dataset, batch_size):
    for i in range(0, len(dataset), batch_size):
        yield dataset[i:i+batch_size]

def pad_batch(batch):
    sentences, labels = zip(*batch)

    max_len = max(len(s) for s in sentences)

    padded = []
    for s in sentences:
        padded.append(s + [0] * (max_len - len(s)))

    return torch.tensor(padded), torch.tensor(labels)

for review, sentiment in zip(df["review"], df["sentiment"]):
    x = encode_sentence(review)
    y = label_to_index[sentiment]
    dataset.append((x, y))


def loss_fn(t, y_index):
    return -torch.log(t[y_index] + 1e-9)


model = AttentionModel(
    vocab_size=len(word_to_index),
    embedding_dim=embedding_dim,
    hidden_dim=8,
    num_classes=len(labels)
)

learning_rate = 0.1

if __name__ == "__main__":


    batch_size = 100

    for epoch in range(200):
        total_loss = 0

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i+batch_size]
            x_batch, y_batch = pad_batch(batch)   # (B, L), (B)

            # forward
            t_batch = model.forward(x_batch)      # (B, num_classes)

            # loss (vectorised)
            probs = t_batch[range(len(y_batch)), y_batch]
            loss = -torch.log(probs + 1e-9).mean()

            # backward
            loss.backward()

            # update
            for param in [model.E, model.Wa, model.ba, model.w, model.Wc, model.bc]:
                param.data -= learning_rate * param.grad
                param.grad.zero_()

            total_loss += loss.item()


        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss:.4f}")



    torch.save({
        "E": model.E.detach(),
        "Wa": model.Wa.detach(),
        "ba": model.ba.detach(),
        "w": model.w.detach(),
        "Wc": model.Wc.detach(),
        "bc": model.bc.detach(),
    }, "model_weights.pth")