import json, math
import matplotlib.pyplot as plt

with open("output/Qlora/trainer_state.json") as f:
    state = json.load(f)

logs = state["log_history"]
steps, loss, lr, gnorm = [], [], [], []

for e in logs:
    if "step" in e and "loss" in e:
        steps.append(e["step"])
        loss.append(e["loss"])
    if "step" in e and "learning_rate" in e:
        lr.append((e["step"], e["learning_rate"]))
    if "step" in e and "grad_norm" in e:
        gnorm.append((e["step"], e["grad_norm"]))

# Plot training loss
plt.figure()
plt.plot(steps, loss)
plt.xlabel("Step")
plt.ylabel("Train loss")
plt.title("Training loss vs step")
plt.show()

# Optional: training perplexity
ppl = [math.exp(l) for l in loss]
plt.figure()
plt.plot(steps, ppl)
plt.xlabel("Step")
plt.ylabel("Train perplexity (exp(loss))")
plt.title("Training perplexity vs step")
plt.show()

# LR schedule
if lr:
    s_lr, y_lr = zip(*lr)
    plt.figure()
    plt.plot(s_lr, y_lr)
    plt.xlabel("Step")
    plt.ylabel("Learning rate")
    plt.title("LR vs step")
    plt.show()

# Grad norm
if gnorm:
    s_g, y_g = zip(*gnorm)
    plt.figure()
    plt.plot(s_g, y_g)
    plt.xlabel("Step")
    plt.ylabel("Grad norm")
    plt.title("Grad norm vs step")
    plt.show()
