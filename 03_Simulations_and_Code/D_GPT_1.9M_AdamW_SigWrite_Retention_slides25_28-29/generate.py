"""Generate text from the final trained GPT (step 4000).  usage: python generate.py "def " 300"""
import sys, torch, train_gpt as T
m = T.GPT(T.CFG)
m.load_state_dict(torch.load("gpt_final_step4000.pt"))
m.eval()
prompt = sys.argv[1] if len(sys.argv) > 1 else "def "
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
idx = torch.tensor([list(prompt.encode())])
with torch.no_grad():
    for _ in range(n):
        p = torch.softmax(m(idx[:, -T.CFG["T"]:])[:, -1] / 0.8, -1)   # temperature 0.8
        idx = torch.cat([idx, torch.multinomial(p, 1)], 1)
print(bytes(idx[0].tolist()).decode("utf-8", "replace"))
