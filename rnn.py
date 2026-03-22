import numpy as np
import torch.nn as nn

data = np.sin(np.linspace(0,100,1000))

def create_dataset(data, seq_len=10):
    X,y = [],[]
    for i in range(len(data)-seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

X,y = create_dataset(data)
X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
y = torch.tensor(y, dtype=torch.float32)

class Model(nn.Module):
    def __init__(self, type="RNN"):
        super().__init__()
        if type=="RNN":
            self.rnn = nn.RNN(1,32,batch_first=True)
        elif type=="LSTM":
            self.rnn = nn.LSTM(1,32,batch_first=True)
        else:
            self.rnn = nn.GRU(1,32,batch_first=True)
        self.fc = nn.Linear(32,1)

    def forward(self,x):
        out,_ = self.rnn(x)
        return self.fc(out[:,-1,:])

def train(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    losses = []
    for epoch in range(20):
        optimizer.zero_grad()
        out = model(X)
        loss = loss_fn(out.squeeze(), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses

rnn = train(Model("RNN"))
lstm = train(Model("LSTM"))
gru = train(Model("GRU"))

plt.plot(rnn,label="RNN")
plt.plot(lstm,label="LSTM")
plt.plot(gru,label="GRU")
plt.legend()
plt.title("RNN Comparison")
plt.savefig("/content/outputs/rnn_loss.png")
plt.show()
