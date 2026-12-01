"""Run the local vLLM engine in its own interpreter, once per automatic job."""

import json
from pathlib import Path
import sys

from clipping.providers.base import ContextOverflowError, InvalidOutputError
from clipping.providers.parsing import parse_clips
from highlight import CONTEXT_LIMIT, select_highlights


class Qwen:
    def __init__(self):
        from vllm import LLM

        self.engine = LLM(model="/opt/qwen3-4b-awq", dtype="half", quantization="awq",
                          max_model_len=CONTEXT_LIMIT, max_num_seqs=1, swap_space=0,
                          enforce_eager=True, gpu_memory_utilization=0.75)
        self.tokenizer = self.engine.get_tokenizer()

    def _tokens(self, messages):
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False)

    def token_count(self, messages):
        return len(self._tokens(messages))

    def complete(self, messages, schema, budget):
        from vllm import SamplingParams
        from vllm.sampling_params import GuidedDecodingParams

        tokens = self._tokens(messages)
        if len(tokens) + budget > CONTEXT_LIMIT:
            raise ContextOverflowError("Highlight request exceeds the model context.")
        params = SamplingParams(temperature=0, max_tokens=budget, guided_decoding=GuidedDecodingParams(json=schema))
        result, = self.engine.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)
        answer, = result.outputs
        if answer.finish_reason != "stop":
            raise InvalidOutputError("Qwen did not finish its structured highlight response.")
        item, = parse_clips(answer.text, schema)
        return item


if __name__ == "__main__":
    result = select_highlights(sys.stdin.read(), Qwen(), int(sys.argv[2]))
    Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
