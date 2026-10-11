from types import SimpleNamespace
import sys

from cdup.contexts.api import teacher_candidates
from cdup.evaluation.webshop_prompt import render_spark_prompt
from cdup.label import generate


def product_prompt():
    prompt, _ = render_spark_prompt(
        task_description="Find a shirt with color: red, and size: medium, and price lower than 30 dollars",
        current_observation="Shirt",
        admissible_actions="'click[red]', 'click[medium]', 'click[buy now]'",
        init=True,
    )
    return prompt


def test_final_webshop_teacher_components():
    prompt = product_prompt()
    qwen = teacher_candidates("webshop", "qwen", prompt)
    llama = teacher_candidates("webshop", "llama", prompt)
    assert len(qwen) == 1 and len(llama) == 3
    assert qwen[0]["max_tokens"] == 160
    assert llama[-1]["messages"][0]["role"] == "system"
    assert all(c["messages"][-1]["role"] == "user" for c in qwen + llama)
    assert all("{{" not in c["context"] for c in qwen + llama)


def test_offline_label_preserves_ordinary_prompt(monkeypatch):
    prompt = product_prompt()
    requests = []

    def create(**request):
        requests.append(request)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="<think>The requested color is offered.</think><action>click[red]</action>"
                    )
                )
            ]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kwargs: client)
    )
    state = dict(state_id="one", prompt=prompt, available_actions=["click[red]"])
    rows = generate(
        [state],
        "webshop",
        "qwen",
        base_url="http://localhost",
        model_name="policy",
        workers=1,
    )
    assert rows[0]["accepted"]
    assert rows[0]["prompt"] == prompt
    assert rows[0]["teacher_messages"] != [dict(role="user", content=prompt)]
    assert len(requests) == 1
