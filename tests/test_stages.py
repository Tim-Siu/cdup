from cdup.stages.scienceworld import episode_stages
from cdup.data import prepare, _stage_labels


def test_scienceworld_current_action_cannot_change_its_stage():
    ep = dict(
        task_description="Find it and move it to the red box in the kitchen.",
        steps=[
            dict(
                step_idx=0,
                observation="This room is called the bedroom.",
                projected_action="focus on bird",
                next_observation="You focus on the bird.",
                reward=10,
            ),
            dict(
                step_idx=1,
                observation="You focus on the bird.",
                projected_action="pick up bird",
                next_observation="You move the bird to the inventory.",
                reward=10,
            ),
            dict(
                step_idx=2,
                observation="You move the bird to the inventory.",
                projected_action="teleport to kitchen",
                next_observation="You teleport to the kitchen.",
                reward=0,
            ),
            dict(
                step_idx=3,
                observation="You teleport to the kitchen.",
                projected_action="move bird to red box",
                next_observation="Done",
                reward=100,
            ),
        ],
    )
    assert [r["stage"] for r in episode_stages(ep).values()] == [
        "search",
        "focus",
        "pick_up",
        "box_room",
    ]
    ep["steps"][-1].update(
        projected_action="look around", reward=-100, next_observation="Failed"
    )
    assert episode_stages(ep)[3]["stage"] == "box_room"


def test_direct_purchase_contributes_to_cumulative_option_reach():
    prompt = "Your admissible actions of the current situation are: ['click[buy now]', 'click[red]']."
    ep = dict(
        episode_key="shopping-1",
        steps=[
            dict(prompt=prompt, observation=prompt, executed_action="click[buy now]")
        ],
    )
    labels, _, _, furthest = _stage_labels(ep, "webshop")
    assert labels[0]["stage"] == "product_page"
    assert furthest == 4
    _, report = prepare([ep], "webshop")
    assert report["shopping"]["reach"] == [1, 1, 1, 1, 1]


def test_no_success_field_needed_for_selection():
    prompt = "Your admissible actions of the current situation are: ['search[<your query>]']."
    ep = dict(
        episode_key="shopping-1",
        steps=[
            dict(prompt=prompt, observation=prompt, executed_action="search[red shirt]")
        ],
    )
    left = prepare([ep], "webshop")
    ep["success"] = True
    ep["teacher_target"] = "click[buy now]"
    assert left == prepare([ep], "webshop")


def _find_episode(last_action):
    task = "Your task is to find a(n) animal. First, focus on the thing. Then, move it to the red box in the kitchen."
    steps = [
        dict(
            observation="This room is called the bedroom.",
            projected_action="focus on bird",
            next_observation="You focus on the bird.",
            reward=10,
        ),
        dict(
            observation="You focus on the bird.",
            projected_action="pick up bird",
            next_observation="You move the bird to the inventory.",
            reward=10,
        ),
        dict(
            observation="You move the bird to the inventory.",
            projected_action="teleport to kitchen",
            next_observation="You teleport to the kitchen.",
            reward=0,
        ),
        dict(
            observation="You teleport to the kitchen.",
            projected_action=last_action,
            next_observation="Done",
            reward=0,
        ),
    ]
    return dict(episode_key="find-1", task_description=task, steps=steps)


def test_move_issued_is_reached_by_an_action_and_holds_no_state():
    states, report = prepare([_find_episode("move bird to red box")], "scienceworld")
    assert [s["stage"] for s in states] == ["search", "focus", "pick_up", "box_room"]
    assert report["find"]["reach"] == [1, 1, 1, 1, 1]
    _, report = prepare([_find_episode("look around")], "scienceworld")
    assert report["find"]["reach"] == [1, 1, 1, 1, 0]


def test_lifespan_states_follow_the_find_bottleneck_stage():
    lifespan = dict(
        episode_key="life-1",
        task_description="Your task is to find the animal with the longest life span, then the shortest.",
        steps=[
            dict(
                observation="This room is called the outside.",
                projected_action="focus on crocodile",
                next_observation="You focus on the crocodile.",
                reward=50,
            ),
            dict(
                observation="You focus on the crocodile.",
                projected_action="look around",
                next_observation="",
                reward=0,
            ),
        ],
    )
    finds = [_find_episode("look around") for _ in range(10)]
    for i, ep in enumerate(finds):
        ep["episode_key"] = f"find-{i}"
        if i:  # Only one of ten find episodes reaches the focus stage.
            ep["steps"] = ep["steps"][:1]
            ep["steps"][0]["reward"] = 0
    states, report = prepare(finds + [lifespan], "scienceworld", threshold=0.2)
    assert report["find"]["bottleneck"] == 1
    assert report["lifespan"]["bottleneck"] == 1
    assert [s["bottleneck"] for s in states if s["family"] == "lifespan"] == [False, True]
    _, report = prepare(finds + [lifespan], "scienceworld", threshold=0.05)
    assert report["lifespan"]["bottleneck"] is None
