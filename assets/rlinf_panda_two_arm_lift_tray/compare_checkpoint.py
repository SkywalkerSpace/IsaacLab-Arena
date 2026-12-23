import torch, collections

path = "/home/mayuhang/IsaacLab-Arena/models/logs/rlinf/20261222-08-28-07-panda_two_arm_lift_tray/panda_two_arm_lift_tray_gr00t_n1d6/checkpoints/"

a_path = path + "global_step_10/actor/model_state_dict/full_weights.pt"
b_path = path + "global_step_50/actor/model_state_dict/full_weights.pt"

a = torch.load(a_path, map_location="cpu")
b = torch.load(b_path, map_location="cpu")
s = collections.defaultdict(lambda: [0, 0])
for k in a:
    g = ".".join(k.split(".")[:2])
    s[g][0] += (a[k] != b[k]).sum().item()
    s[g][1] += a[k].numel()
for g, (c, n) in s.items():
    print(f"{g:40s} changed {c/n:.2%}")
