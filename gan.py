class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(100,256),
            nn.ReLU(),
            nn.Linear(256,784),
            nn.Tanh()
        )
    def forward(self,x):
        return self.net(x)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784,256),
            nn.LeakyReLU(0.2),
            nn.Linear(256,1),
            nn.Sigmoid()
        )
    def forward(self,x):
        return self.net(x)

G = Generator()
D = Discriminator()

opt_g = torch.optim.Adam(G.parameters(), lr=0.0002)
opt_d = torch.optim.Adam(D.parameters(), lr=0.0002)
loss_fn = nn.BCELoss()

for epoch in range(10):
    for images,_ in trainloader:
        images = images.view(-1,784)

        real = torch.ones(images.size(0),1)
        fake = torch.zeros(images.size(0),1)

        z = torch.randn(images.size(0),100)
        fake_img = G(z)

        loss_d = loss_fn(D(images),real) + loss_fn(D(fake_img.detach()),fake)
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()

        loss_g = loss_fn(D(fake_img),real)
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()

    print("Epoch",epoch)

    if epoch%2==0:
        sample = G(torch.randn(1,100)).view(28,28).detach()
        plt.imshow(sample,cmap='gray')
        plt.savefig(f"/content/outputs/gan_{epoch}.png")
        plt.show()