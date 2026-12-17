"""Select the serving adapters at the workflow boundary."""


def capture_adapter(framework: str):
    if framework == "sglang":
        from markov.adapters.sglang import capture
    elif framework == "ktransformers":
        from markov.adapters.ktransformers import capture
    else:
        raise ValueError(f"Inference capture does not support framework {framework}")

    return capture


def memory_adapter(framework: str):
    if framework == "sglang":
        from markov.adapters.sglang import memory
    elif framework == "ktransformers":
        from markov.adapters.ktransformers import memory
    else:
        raise ValueError(f"No serving memory model for {framework}")

    return memory
