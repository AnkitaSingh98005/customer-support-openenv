from fastapi import FastAPI
from env import CustomerSupportEmailEnv

app = FastAPI()

env = CustomerSupportEmailEnv()

@app.post("/reset")
def reset():
    state = env.reset()
    return {"state": state.dict()}

@app.post("/step")
def step(action: str):
    result = env.step(action)
    return {
        "observation": result.observation,
        "reward": result.reward,
        "done": result.done
    }

@app.get("/state")
def state():
    return {"state": env.state().dict()}