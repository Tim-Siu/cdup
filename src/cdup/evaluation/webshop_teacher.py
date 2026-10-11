"""Page-conditional self-teacher, used for target generation and the in-context teacher."""

from examples.prompt_agent.local_vllm_alfworld import (
    LocalOpenAIAgent,
    extract_response_text,
    has_action_format,
)
from ..contexts.api import teacher_candidates, accepts


def make_teacher(model):
    class WebShopTeacher(LocalOpenAIAgent):
        def get_action(self, observation):
            for candidate in teacher_candidates("webshop", model, observation):
                request = dict(
                    model=self.model_name,
                    messages=candidate["messages"],
                    temperature=self.temperature,
                    max_completion_tokens=self.max_completion_tokens,
                    n=1,
                )
                if self.extra_body:
                    request["extra_body"] = self.extra_body
                result = self.client.chat.completions.create(**request)
                text = extract_response_text(result).strip()
                if accepts(observation, text, candidate):
                    break
            return text, has_action_format(text), None

    return WebShopTeacher
