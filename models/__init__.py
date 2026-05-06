from models.dmsa_cloudnet import build_dmsa_cloudnet

MODEL_REGISTRY = {
    "dmsa_cloudnet": build_dmsa_cloudnet,
}


def get_model(name: str):
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name]()
