"""Model output is checked by rules in code: one repair is allowed, then the job stops."""

import pytest

from creative_operator.errors import PermanentError
from creative_operator.models import Angle, AngleScore, Selection, Storyboard, Strategy
from creative_operator.stages.prompt_builder import build_prompt
from creative_operator.stages.storyboard import plan_storyboard
from creative_operator.stages.strategy import plan_strategy


class ScriptedLLM:
    """Returns prepared answers in order and keeps the prompts it was sent."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def ask(self, schema, *, system, prompt, images=()):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def make_strategy(selected: str = "Calm in the chaos") -> Strategy:
    names = ["Calm in the chaos", "The 3am email", "Still going"]
    points = {"Calm in the chaos": 9, "The 3am email": 7, "Still going": 6}
    return Strategy(
        angles=[
            Angle(name=n, target_emotion="relief", hook="h", concept="c", cta="Get covered")
            for n in names
        ],
        selection=Selection(
            selected=selected,
            why_selected="w",
            audience_insight="a",
            why_it_may_perform="p",
            scores=[
                AngleScore(
                    name=n,
                    hook_strength=points[n],
                    clarity=points[n],
                    brand_fit=points[n],
                    producibility=points[n],
                    note="",
                )
                for n in names
            ],
        ),
    )


def too_long(storyboard: Storyboard) -> Storyboard:
    scenes = [scene.model_copy(update={"duration": 8}) for scene in storyboard.scenes]
    return storyboard.model_copy(update={"scenes": scenes})


def test_an_invalid_storyboard_is_repaired_once_with_the_broken_rules(brief, storyboard):
    llm = ScriptedLLM(too_long(storyboard), storyboard)

    result = plan_storyboard(llm, brief, make_strategy())

    assert result == storyboard
    assert len(llm.prompts) == 2
    assert "add up to 24s" in llm.prompts[1]
    assert "the hook must land within 3s" in llm.prompts[1]


def test_a_storyboard_that_is_still_invalid_after_one_repair_stops_the_job(brief, storyboard):
    llm = ScriptedLLM(too_long(storyboard), too_long(storyboard), storyboard)

    with pytest.raises(PermanentError, match="after one repair"):
        plan_storyboard(llm, brief, make_strategy())

    assert len(llm.prompts) == 2


def test_on_screen_text_with_an_invented_number_is_rejected(brief, storyboard):
    claim = storyboard.model_copy(
        update={"end_card": storyboard.end_card.model_copy(update={"headline": "Save 40% today"})}
    )
    llm = ScriptedLLM(claim, storyboard)

    plan_storyboard(llm, brief, make_strategy())

    assert "must not contain digits, prices or percentages" in llm.prompts[1]


def test_selecting_a_lower_scoring_angle_is_sent_back_for_repair(brief):
    llm = ScriptedLLM(make_strategy(selected="Still going"), make_strategy())

    result = plan_strategy(llm, brief)

    assert result.selection.selected == "Calm in the chaos"
    assert "another angle has a higher total score" in llm.prompts[1]


@pytest.mark.parametrize(
    ("model", "first_shot"),
    [("kling3_0", "[Shot 1: slow push-in]"), ("seedance_2_5", "0-3 seconds: slow push-in.")],
)
def test_the_prompt_states_the_look_once_and_labels_shots_the_way_the_model_expects(
    storyboard, model, first_shot
):
    prompt = build_prompt(storyboard, "9:16", model)

    assert prompt.count(storyboard.look.protagonist) == 1
    assert first_shot in prompt
    assert all(scene.video_prompt in prompt for scene in storyboard.scenes)
    assert all(scene.caption not in prompt for scene in storyboard.scenes if scene.caption)
