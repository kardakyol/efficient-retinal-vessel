# optional mixed precision, off unless enable() is called

import torch

_state = {"on": False}


def enable(on=True):
    _state["on"] = bool(on) and torch.cuda.is_available()
    return _state["on"]


def is_on():
    return _state["on"]


def autocast():
    return torch.autocast("cuda", dtype=torch.float16, enabled=_state["on"])


# with mixed precision off this is a pass-through
def make_scaler():
    return torch.amp.GradScaler("cuda", enabled=_state["on"])
