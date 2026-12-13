"""DiffPhysDrone-style student policy (~0.5M params).

  depth [B,1,12,16] -> Conv2d(1,32,k2,s2) LReLU(0.05) -> Conv2d(32,64,k3) LReLU -> Conv2d(64,128,k3) LReLU
                    -> flatten (128*2*4=1024) -> Linear(1024,192)
  state [B,12]      -> Linear(12,192)
  sum -> LReLU -> GRUCell(192,192) -> Linear(192,6) -> tanh  (normalized actions in [-1,1])

StudentPolicy wraps the net for closed-loop use (per-env hidden state, reset(env_ids), act()).
"""
import torch
import torch.nn as nn

from student_obs import DEPTH_HW, STATE_DIM

HIDDEN = 192
ACT_DIM = 6


class StudentNet(nn.Module):
    def __init__(self, state_dim=STATE_DIM, hidden=HIDDEN, act_dim=ACT_DIM):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 2, 2), nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3), nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3), nn.LeakyReLU(0.05),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, 1, *DEPTH_HW)).shape[1]
        self.img_fc = nn.Linear(n_flat, hidden)
        self.state_fc = nn.Linear(state_dim, hidden)
        self.act = nn.LeakyReLU(0.05)
        self.gru = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, act_dim)
        self.hidden = hidden

    def step(self, depth, state, h):
        """One time step. depth [B,1,12,16], state [B,S], h [B,H] -> (action [B,6], h')."""
        x = self.act(self.img_fc(self.conv(depth)) + self.state_fc(state))
        h = self.gru(x, h)
        return torch.tanh(self.head(h)), h

    def forward(self, depth_seq, state_seq, h0):
        """depth_seq [B,T,1,12,16], state_seq [B,T,S] -> actions [B,T,6], h_T."""
        B, T = state_seq.shape[:2]
        # conv/projection batched over time, GRU unrolled
        x = self.act(self.img_fc(self.conv(depth_seq.reshape(B * T, 1, *DEPTH_HW))).reshape(B, T, -1)
                     + self.state_fc(state_seq))
        h, outs = h0, []
        for t in range(T):
            h = self.gru(x[:, t], h)
            outs.append(h)
        return torch.tanh(self.head(torch.stack(outs, 1))), h


def count_macs(net, state_dim=STATE_DIM):
    """Manual multiply-accumulate count per step (batch 1)."""
    macs, x = 0, torch.zeros(1, 1, *DEPTH_HW, device=next(net.parameters()).device)
    for m in net.conv:
        if isinstance(m, nn.Conv2d):
            y = m(x)
            macs += y.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
            x = y
        else:
            x = m(x)
    macs += net.img_fc.in_features * net.img_fc.out_features
    macs += net.state_fc.in_features * net.state_fc.out_features
    macs += 3 * (net.gru.input_size * net.hidden + net.hidden * net.hidden)  # GRUCell: 3 gates x (W_ih x + W_hh h)
    macs += net.head.in_features * net.head.out_features
    return macs


class StudentPolicy:
    """Closed-loop wrapper: keeps a hidden state per env (zeroed on reset)."""

    def __init__(self, net, num_envs, device):
        self.net = net.to(device).eval()
        self.h = torch.zeros(num_envs, net.hidden, device=device)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.h.zero_()
        else:
            self.h[env_ids] = 0.0

    @torch.no_grad()
    def act(self, depth, state):
        a, self.h = self.net.step(depth, state, self.h)
        return a


def load_student(path, num_envs, device="cuda"):
    ck = torch.load(path, map_location=device)
    net = StudentNet(**ck.get("net_kwargs", {}))
    net.load_state_dict(ck["model"])
    return StudentPolicy(net, num_envs, device)


if __name__ == "__main__":
    net = StudentNet()
    print("params:", sum(p.numel() for p in net.parameters()), "MACs/step:", count_macs(net))
    for name, m in net.named_children():
        print(f"  {name}: {sum(p.numel() for p in m.parameters())}")
