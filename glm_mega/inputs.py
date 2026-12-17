"""Deterministic chat inputs and teacher-forced prefixes for a text replica."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path("GLM-5.3-Flash-w8a8")
DATA = (("Magpie-Pro.jsonl", "input"), ("OpenR1-Math-220k.jsonl", "problem"))


@dataclass(frozen=True)
class Prompt:
    source: str
    line: int
    text: str
    ids: tuple[int, ...]

    def tokens(self, length=None):
        if length is None:
            return self.ids
        if not 1 <= length <= 2**20:
            raise ValueError("prompt outside model context")
        return (self.ids * ((length + len(self.ids) - 1) // len(self.ids)))[:length]


def corpus(model=ROOT, data=Path("benchs")):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    files = [data.joinpath(src).read_text().splitlines() for src, _ in DATA]
    if len(files[0]) != len(files[1]):
        raise ValueError("unpaired benchmark inputs")
    for i, pair in enumerate(zip(*files), 1):
        for row, (source, key) in zip(pair, DATA):
            text = json.loads(row)[key]
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True, add_generation_prompt=True, return_dict=True,
            )
            yield Prompt(source, i, text, tuple(encoded["input_ids"]))


def schedule(name, req, prompts):
    """Each case starts at the same corpus offset so overlapping prefixes are reusable."""
    descriptors = []
    for slot, (history, size) in enumerate(req):
        prompt = prompts[slot]
        last = history == 0 and name[0] == 'P'
        total = history + size
        if not history and not last:
            total = 8193  # M and C use the same long candidate across graph sizes.
        tokens = prompt.tokens(total)
        ends = list(range(8192, history, 8192))
        if history:
            ends.append(history)
        ends.append(history + size)
        descriptors.append(dict(request_id=slot, generation=1, prompt=slot,
                                history=history, length=size, decode=bool(history),
                                last=last, cuts=ends, total=total,
                                digest=sha256(json.dumps(tokens).encode()).hexdigest()))
    return descriptors


def freeze(path, model=ROOT, data=Path("benchs")):
    from .budget import cases
    prompts = list(corpus(model, data))
    sources = [model / x for x in ("tokenizer.json", "tokenizer_config.json",
                                    "chat_template.jinja", "config.json")]
    sources += [data / src for src, _ in DATA]
    manifest = dict(files={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                    prompts=[asdict(p) for p in prompts],
                    cases={name: schedule(name, req, prompts) for name, req, y in cases()})
    path.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
    return manifest


def load(path):
    m = json.loads(path.read_text())
    prompts = [Prompt(p["source"], p["line"], p["text"], tuple(p["ids"])) for p in m["prompts"]]
    return prompts, m["cases"]


def sequences(prompts, requests):
    for r in requests:
        tokens = prompts[r["prompt"]].tokens(r["total"])
        if sha256(json.dumps(tokens).encode()).hexdigest() != r["digest"]:
            raise ValueError("token sequence changed")
        yield tokens


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    manifest = freeze(args.path)
    print(len(manifest["prompts"]), "prompts,", len(manifest["cases"]), "cases",
          sha256(args.path.read_bytes()).hexdigest())
