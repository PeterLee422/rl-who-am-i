"""
원본 Qwen 가중치를 고정하고, 단일 GPU에서 답변자용 어댑터로 텍스트를 생성합니다.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessor,
    Qwen3_5ForConditionalGeneration,
)

from .config import DEFAULTS

MODEL = "Qwen/Qwen3.5-9B"


class GameOutputError(ValueError):
    """
    모델의 출력으로 게임을 계속 진행할 수 없을 때 발생하는 예외다.
    """


class SampleLogprobs(LogitsProcessor):
    """
    각 생성 단계에서 선택된 토큰의 로그 확률만 보관한다. 전체 어휘의 로짓을 생성 길이만큼 쌓아 두지 않는다.
    """

    def __init__(self):
        self.last = None
        self.chosen = []

    def take(self, token):
        if self.last is not None:
            self.chosen.append(self.last.gather(1, token[:, None]).reshape(()))

    def __call__(self, input_ids, scores):
        self.take(input_ids[:, -1])
        self.last = scores.float().log_softmax(dim=-1)
        return scores


@dataclass
class Answer:
    context: list[int]
    tokens: list[int]
    logprobs: list[float]


@dataclass
class Generation:
    content: str
    reasoning_content: str
    generated_tokens: int
    error: str | None
    answer: Answer | None = None


class Policy:
    def __init__(
            self,
            revision,
            max_new_tokens,
            *,
            rank=None,
            adapter=None,
            context_length=DEFAULTS["game"]["context_length"],
            lora_alpha_multiplier=DEFAULTS["train"]["lora_alpha_multiplier"],
            target_modules=DEFAULTS["train"]["target_modules"],
        ):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A CUDA GPU with BF16 support is required.")
        
        if not 1 <= max_new_tokens < context_length:
            raise ValueError("Require 1 <= max_new_tokens < context_length.")
        
        self.context_length = context_length

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL,
            revision=revision,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        self.revision = model.config._commit_hash or revision
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=self.revision)
        self.tokenizer.padding_side = "left"
        self.end_think = self.tokenizer.convert_tokens_to_ids("</think>")
        
        if self.tokenizer.convert_ids_to_tokens(self.end_think) != "</think>":
            raise ValueError("Expected a tokenizer with a </think> token.")
        
        if rank is not None:
            # 혼합 구조의 선형 어텐션 블록을 포함해 텍스트 모델의 MLP 층만 선택한다.
            conf = LoraConfig(
                r=rank,
                lora_alpha=lora_alpha_multiplier * rank,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                revision=self.revision,
                target_modules=target_modules,
            )
            model = get_peft_model(model, conf)
        elif adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        
        self.model = model.eval()
        self.max_new_tokens = max_new_tokens
        self.eos = model.generation_config.eos_token_id
        self.eos = [self.eos] if isinstance(self.eos, int) else self.eos

    @torch.no_grad()
    def generate(
        self,
        stage,
        system,
        user, seed,
        *,
        record_answer=False
    ):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
            return_tensors="pt",
            return_dict=True,
        )["input_ids"].to(self.model.device)
        budget = min(self.max_new_tokens, self.context_length - prompt.shape[1])
        if budget < 1:
            raise GameOutputError(f"Prompt exceeds the {self.context_length}-token context.")
        
        # 온도 1에서 전체 토큰 분포를 사용해 TRL의 GRPO 손실과 같은 정책으로 샘플링한다.
        config = GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            repetition_penalty=1.0,
            eos_token_id=self.eos,
            pad_token_id=self.tokenizer.pad_token_id,
            max_new_tokens=budget,
            use_cache=True,
        )
        capture = SampleLogprobs() if record_answer else None
        adapter_scope = nullcontext()

        if stage != "defend" and isinstance(self.model, PeftModel):
            adapter_scope = self.model.disable_adapter()

        with adapter_scope, torch.random.fork_rng(devices=[prompt.device]):
            torch.cuda.manual_seed(seed)
            output = self.model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                generation_config=config,
                logits_processor=[capture] if capture is not None else None,
            )
        ids = output[0, prompt.shape[1] :].tolist()
        # 프롬프트 템플릿이 <think>를 열기 때문에 추론이 끝나야 공개 답변을 게임에 전달할 수 있다.
        boundary = ids.index(self.end_think) if self.end_think in ids else len(ids)
        end = min(boundary + 1, len(ids))
        reasoning = self.tokenizer.decode(ids[:boundary], skip_special_tokens=True).strip()
        public = self.tokenizer.decode(ids[end:], skip_special_tokens=True).strip()
        error = None
        
        if not ids or ids[-1] not in self.eos:
            error = "Generation reached the token limit."
        elif not public:
            error = "No public answer after reasoning."
        answer = None

        if capture is not None and not error:
            capture.take(output[:, -1])
            logps = torch.stack(capture.chosen).tolist()
            # 추론은 답변을 생성할 때의 문맥으로 사용한다. 공개 답변과 종료 토큰에만 손실을 적용한다.
            answer = Answer(prompt[0].tolist() + ids[:end], ids[end:], logps[end:])
        
        return Generation(public, reasoning, len(ids), error, answer)
